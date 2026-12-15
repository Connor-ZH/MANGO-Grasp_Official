import os
import json
import math
import random
import numpy as np
import torch
import trimesh
import pytorch_kinematics as pk

from mango.paths import ROOT_DIR

from mango.geometry.func_utils import farthest_point_sampling
from mango.geometry.mesh_utils import load_link_geometries
from mango.geometry.rotation import (
    axisangle_to_matrix, matrix_to_euler, matrix_to_rot6d, q_euler_to_q_rot6d,
    q_rot6d_to_q_euler, rot6d_to_matrix,
)

def _axis_angle_rotation(axis: str, angle: torch.Tensor) -> torch.Tensor:
    """
    Return the rotation matrices for one of the rotations about an axis
    of which Euler angles describe, for each value in the angle tensor.
    """

    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    elif axis == "Z":
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    else:
        raise ValueError("letter must be either X, Y or Z.")

    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

def euler_angles_to_matrix(euler_angles: torch.Tensor, convention: str) -> torch.Tensor:
    """
    Convert rotations given as Euler angles in radians to rotation matrices.
    
    Args:
        euler_angles: tensor of shape (..., 3)
        convention: string of 3 letters from {"X", "Y", "Z"} (e.g., "XYZ")
    """


    if euler_angles.dim() == 0 or euler_angles.shape[-1] != 3:
        raise ValueError("Invalid input euler angles.")
    if len(convention) != 3:
        raise ValueError("Convention must have 3 letters.")
    if convention[1] in (convention[0], convention[2]):
        raise ValueError(f"Invalid convention {convention}.")
    for letter in convention:
        if letter not in ("X", "Y", "Z"):
            raise ValueError(f"Invalid letter {letter} in convention string.")
    
    matrices = [
        _axis_angle_rotation(c, e)
        for c, e in zip(convention, torch.unbind(euler_angles, -1))
    ]
    
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])

class HandModel:
    def __init__(
        self,
        robot_name,
        urdf_path,
        meshes_path,
        links_pc_path,
        device,
        link_num_points=512
    ):
        self.robot_name = robot_name
        self.urdf_path = urdf_path
        self.meshes_path = meshes_path
        self.device = device

        self.pk_chain = pk.build_chain_from_urdf(open(urdf_path).read()).to(dtype=torch.float32, device=device)
        self.dof = len(self.pk_chain.get_joint_parameter_names())
        self.links_pc = None
        self.links_pc_weights = None
        if links_pc_path is not None:
            keypoints = torch.load(links_pc_path, map_location=device, weights_only=True)
            self.links_pc = keypoints["filtered"]
            self.links_pc_weights = keypoints["weights"]

        self.meshes = load_link_geometries(robot_name, self.urdf_path, self.pk_chain.get_link_names())

        self.vertices = {}
        removed_links = json.load(open(os.path.join(ROOT_DIR, 'mango/datasets/removed_links.json')))[robot_name]
        for link_name, link_mesh in self.meshes.items():
            if link_name in removed_links:
                continue
            v = link_mesh.sample(link_num_points)
            self.vertices[link_name] = v

        self.frame_status = None


        # Align the local palm-back axis with the sampled outward normal.
        self.gs_init_normal_shift = 0.0001
        if self.robot_name == "shadowhand":
            self.gs_anchor_local_shift = torch.tensor([0.0, 0.020, -0.015], device=self.device)
            self.base_to_anchor_offset = torch.tensor([0.0, -0.060, 0.31301], device=self.device)
            self.base_to_anchor_offset = self.base_to_anchor_offset + self.gs_anchor_local_shift
            self.gs_backward_axis = torch.tensor([0.0, 1.0, 0.0], device=self.device)
        elif self.robot_name == "allegro":
            self.base_to_anchor_offset = torch.tensor([0.1, 0.0, 0.0], device=self.device)
            self.gs_backward_axis = torch.tensor([-1.0, 0.0, 0.0], device=self.device)
        elif self.robot_name == "barrett":
            self.base_to_anchor_offset = torch.tensor([0.0, 0.0, 0.1], device=self.device)
            self.gs_backward_axis = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        elif self.robot_name == "sharpa":
            self.base_to_anchor_offset = torch.tensor([0.05, 0.0, 0.05], device=self.device)
            self.gs_backward_axis = torch.tensor([-1.0, 0.0, 0.0], device=self.device)
        else:
            raise ValueError(f"Unsupported hand: {robot_name}")
        self.gs_backward_axis = self.gs_backward_axis / (torch.norm(self.gs_backward_axis) + 1e-8)
        self._packed_links_pc_cache = {}
        self._self_collision_mask_cache = {}

    def _place_anchor_euler(self, q_euler, anchor_position):
        """
        q_euler: (6 + DOF,)
        Sets root translation so anchor link is at anchor_position.
        """
        q_euler = q_euler.clone()
        R = euler_angles_to_matrix(q_euler[3:6], convention="XYZ")
        anchor_position = torch.as_tensor(anchor_position, dtype=q_euler.dtype, device=q_euler.device)
        base_to_anchor_offset = self.base_to_anchor_offset.to(device=q_euler.device, dtype=q_euler.dtype)
        q_euler[:3] = anchor_position - (R @ base_to_anchor_offset)
        return q_euler

    def _place_anchor_rot6d(self, q_rot6d, anchor_position):
        """
        q_rot6d: (9 + DOF,)
        Sets root translation so anchor link is at anchor_position.
        """
        q_rot6d = q_rot6d.clone()
        R = rot6d_to_matrix(q_rot6d[3:9])
        anchor_position = torch.as_tensor(anchor_position, dtype=q_rot6d.dtype, device=q_rot6d.device)
        base_to_anchor_offset = self.base_to_anchor_offset.to(device=q_rot6d.device, dtype=q_rot6d.dtype)
        q_rot6d[:3] = anchor_position - (R @ base_to_anchor_offset)
        return q_rot6d

    def _center_anchor_rot6d(self, q_rot6d):
        """
        q_rot6d: (9 + DOF,)
        Sets root translation so anchor link is at origin.
        """
        anchor_position = torch.zeros(3, dtype=q_rot6d.dtype, device=q_rot6d.device)
        return self._place_anchor_rot6d(q_rot6d, anchor_position)

    def _axis_angle_to_matrix(self, axis, angle):
        axis_norm = torch.norm(axis)
        if axis_norm < 1e-8:
            return torch.eye(3, dtype=axis.dtype, device=axis.device)
        axis = axis / axis_norm
        x, y, z = axis
        c = torch.cos(angle)
        s = torch.sin(angle)
        one_c = 1.0 - c
        return torch.stack([
            torch.stack([c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s]),
            torch.stack([y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s]),
            torch.stack([z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c]),
        ])

    def _rotation_between_axes(self, source_axis, target_axis):
        source_norm = torch.norm(source_axis)
        target_norm = torch.norm(target_axis)
        if source_norm < 1e-8 or target_norm < 1e-8:
            return torch.eye(3, dtype=source_axis.dtype, device=source_axis.device)
        source_axis = source_axis / source_norm
        target_axis = target_axis / target_norm
        dot = torch.clamp(torch.dot(source_axis, target_axis), -1.0, 1.0)

        if dot > 1.0 - 1e-6:
            return torch.eye(3, dtype=source_axis.dtype, device=source_axis.device)

        if dot < -1.0 + 1e-6:
            helper = torch.tensor([1.0, 0.0, 0.0], dtype=source_axis.dtype, device=source_axis.device)
            if torch.abs(torch.dot(helper, source_axis)) > 0.9:
                helper = torch.tensor([0.0, 1.0, 0.0], dtype=source_axis.dtype, device=source_axis.device)
            axis = torch.cross(source_axis, helper, dim=0)
            return self._axis_angle_to_matrix(axis, torch.tensor(math.pi, dtype=source_axis.dtype, device=source_axis.device))

        axis = torch.cross(source_axis, target_axis, dim=0)
        angle = torch.acos(dot)
        return self._axis_angle_to_matrix(axis, angle)

    def _sample_gs_anchor(self, gaussian_center, gaussian_normal, normal_shift=None, gaussian_idx=None):
        """
        Pick one Gaussian and shift along its normal to get the hand anchor point.
        """
        gaussian_center = torch.as_tensor(gaussian_center, dtype=torch.float32, device=self.device)
        gaussian_normal = torch.as_tensor(gaussian_normal, dtype=torch.float32, device=self.device)

        if gaussian_center.dim() == 1:
            center = gaussian_center
            normal = gaussian_normal
        elif gaussian_center.dim() == 2:
            if gaussian_idx is None:
                gaussian_idx = torch.randint(gaussian_center.shape[0], (1,), device=gaussian_center.device).item()
            center = gaussian_center[gaussian_idx]
            normal = gaussian_normal[gaussian_idx]
        else:
            raise ValueError(f"Expected gaussian_center shape (3,) or (N, 3), got {tuple(gaussian_center.shape)}")

        normal_norm = torch.norm(normal)
        if not torch.isfinite(normal_norm) or normal_norm < 1e-8:
            raise ValueError("Gaussian anchor requires a nonzero finite normal")
        normal = normal / normal_norm
        if normal_shift is None:
            normal_shift = self.gs_init_normal_shift
        anchor_position = center + normal * float(normal_shift)
        return center, anchor_position, normal
    
    def get_joint_orders(self):
        return [joint.name for joint in self.pk_chain.get_joints()]

    def update_status(self, q):
        if q.shape[-1] != self.dof:
            q = q_rot6d_to_q_euler(q)
        self.frame_status = self.pk_chain.forward_kinematics(q.to(self.device))

    def _get_tensor_cache_key(self, device, dtype):
        return (device.type, device.index, str(dtype))

    def _build_packed_links_pc_cache(self, device, dtype):
        if self.links_pc is None:
            return None

        link_names = []
        points_homogeneous = []
        point_link_indices = []
        weights_flat = []

        for link_index, (link_name, link_pc) in enumerate(self.links_pc.items()):
            if not torch.is_tensor(link_pc):
                link_pc = torch.tensor(link_pc, dtype=dtype, device=device)
            else:
                link_pc = link_pc.to(device=device, dtype=dtype)

            homogeneous_column = torch.ones((link_pc.shape[0], 1), dtype=dtype, device=device)
            points_homogeneous.append(torch.cat([link_pc, homogeneous_column], dim=1))
            point_link_indices.append(
                torch.full((link_pc.shape[0],), link_index, dtype=torch.long, device=device)
            )
            link_names.append(link_name)

            weights = torch.as_tensor(self.links_pc_weights[link_name], dtype=dtype, device=device)
            if weights.numel() != len(link_pc):
                raise ValueError(f"Keypoint and contact counts disagree for {link_name}")
            weights_flat.append(weights.reshape(-1))

        packed_points_homogeneous = torch.cat(points_homogeneous, dim=0)
        packed_link_indices = torch.cat(point_link_indices, dim=0)
        frame_indices = self.pk_chain.get_frame_indices(*link_names)
        relevant_chain_indices = sorted(
            {
                chain_idx
                for frame_idx in frame_indices.tolist()
                for chain_idx in self.pk_chain.parents_indices[frame_idx].tolist()
            },
            key=lambda chain_idx: len(self.pk_chain.parents_indices[chain_idx]),
        )
        chain_idx_to_local = {chain_idx: local_idx for local_idx, chain_idx in enumerate(relevant_chain_indices)}
        parent_local_indices = []
        joint_indices = []
        joint_types = []
        static_offsets = []
        depth_groups = {}
        depths = []
        for chain_idx in relevant_chain_indices:
            parents = self.pk_chain.parents_indices[chain_idx]
            parent_local_idx = chain_idx_to_local[parents[-2].item()] if len(parents) > 1 else -1
            parent_local_indices.append(parent_local_idx)
            depth = 0 if parent_local_idx < 0 else depths[parent_local_idx] + 1
            depths.append(depth)
            depth_groups.setdefault(depth, []).append(len(parent_local_indices) - 1)
            joint_indices.append(int(self.pk_chain.joint_indices[chain_idx].item()))
            joint_types.append(int(self.pk_chain.joint_type_indices[chain_idx].item()))

            link_offset = self.pk_chain.link_offsets[chain_idx]
            if link_offset is not None:
                link_offset = link_offset.to(device=device, dtype=dtype)
            joint_offset = self.pk_chain.joint_offsets[chain_idx]
            if joint_offset is not None:
                joint_offset = joint_offset.to(device=device, dtype=dtype)
            if link_offset is None:
                static_offset = joint_offset
            elif joint_offset is None:
                static_offset = link_offset
            else:
                static_offset = link_offset @ joint_offset
            static_offsets.append(static_offset)

        link_parent_chains = [self.pk_chain.parents_indices[int(frame_idx)].tolist() for frame_idx in frame_indices.tolist()]
        link_graph_distances = torch.zeros((len(link_names), len(link_names)), dtype=torch.long, device=device)
        for i, parents_i in enumerate(link_parent_chains):
            for j, parents_j in enumerate(link_parent_chains):
                common_prefix_len = 0
                for node_i, node_j in zip(parents_i, parents_j):
                    if node_i != node_j:
                        break
                    common_prefix_len += 1
                link_graph_distances[i, j] = (len(parents_i) - common_prefix_len) + (len(parents_j) - common_prefix_len)

        return {
            "link_names": link_names,
            "points_homogeneous": packed_points_homogeneous,
            "point_link_indices": packed_link_indices,
            "link_index_column": packed_link_indices.to(dtype=dtype).view(1, -1, 1),
            "weights": torch.cat(weights_flat, dim=0).view(1, -1),
            "axes": self.pk_chain.axes.to(device=device, dtype=dtype),
            "identity_44": torch.eye(4, dtype=dtype, device=device).view(1, 1, 4, 4),
            "frame_indices": frame_indices,
            "link_parent_chains": link_parent_chains,
            "link_graph_distances": link_graph_distances,
            "relevant_chain_indices": relevant_chain_indices,
            "parent_local_indices": parent_local_indices,
            "output_local_indices": [chain_idx_to_local[int(frame_idx)] for frame_idx in frame_indices.tolist()],
            "output_local_indices_tensor": torch.tensor(
                [chain_idx_to_local[int(frame_idx)] for frame_idx in frame_indices.tolist()],
                dtype=torch.long,
                device=device,
            ),
            "joint_indices": joint_indices,
            "joint_types": joint_types,
            "static_offsets": static_offsets,
            "depth_groups": [
                {
                    "local_indices": local_indices,
                    "parent_local_indices": [parent_local_indices[idx] for idx in local_indices],
                    "is_root_group": all(parent_local_indices[idx] < 0 for idx in local_indices),
                    "static_offsets": torch.cat([static_offsets[idx] for idx in local_indices], dim=0),
                    "joint_indices": [joint_indices[idx] for idx in local_indices],
                    "joint_types": [joint_types[idx] for idx in local_indices],
                    "local_indices_tensor": torch.tensor(local_indices, dtype=torch.long, device=device),
                    "parent_local_indices_tensor": torch.tensor(
                        [parent_local_indices[idx] for idx in local_indices],
                        dtype=torch.long,
                        device=device,
                    ),
                    "joint_indices_tensor": torch.tensor(
                        [joint_indices[idx] for idx in local_indices],
                        dtype=torch.long,
                        device=device,
                    ),
                    "rev_positions_tensor": torch.nonzero(
                        torch.tensor(
                            [joint_types[idx] for idx in local_indices],
                            dtype=torch.long,
                            device=device,
                        ) == 1,
                        as_tuple=False,
                    ).view(-1),
                    "pris_positions_tensor": torch.nonzero(
                        torch.tensor(
                            [joint_types[idx] for idx in local_indices],
                            dtype=torch.long,
                            device=device,
                        ) == 2,
                        as_tuple=False,
                    ).view(-1),
                    "rev_joint_indices_tensor": torch.tensor(
                        [
                            joint_indices[idx]
                            for idx in local_indices
                            if joint_types[idx] == 1
                        ],
                        dtype=torch.long,
                        device=device,
                    ),
                    "pris_joint_indices_tensor": torch.tensor(
                        [
                            joint_indices[idx]
                            for idx in local_indices
                            if joint_types[idx] == 2
                        ],
                        dtype=torch.long,
                        device=device,
                    ),
                }
                for _, local_indices in sorted(depth_groups.items())
            ],
        }

    def _get_packed_links_pc_cache(self, device, dtype):
        cache_key = self._get_tensor_cache_key(device, dtype)
        if cache_key not in self._packed_links_pc_cache:
            self._packed_links_pc_cache[cache_key] = self._build_packed_links_pc_cache(device=device, dtype=dtype)
        return self._packed_links_pc_cache[cache_key]

    def get_point_backend_debug_info(self, q_batch, backend="torch"):
        if backend != "torch":
            raise ValueError("Only the 'torch' hand-points backend is supported.")
        return {
            "requested_backend": backend,
            "active_backend": "torch",
            "robot_name": self.robot_name,
            "torch_device": str(q_batch.device),
            "torch_dtype": str(q_batch.dtype),
        }

    def get_links_pc_self_collision_mask(self, device=None, dtype=torch.float32, adjacent_link_gap=2):
        if device is None:
            device = self.device
        cache_key = (device.type, device.index, str(dtype), int(adjacent_link_gap))
        cached = self._self_collision_mask_cache.get(cache_key)
        if cached is not None:
            return cached

        packed_cache = self._get_packed_links_pc_cache(device=device, dtype=dtype)
        if packed_cache is None:
            raise ValueError("Robot link point cloud is not loaded.")

        link_graph_distances = packed_cache["link_graph_distances"]
        point_link_indices = packed_cache["point_link_indices"]
        link_pair_mask = (link_graph_distances > int(adjacent_link_gap)).to(dtype=dtype)
        point_pair_mask = link_pair_mask.index_select(0, point_link_indices).index_select(1, point_link_indices)
        point_pair_mask = point_pair_mask.unsqueeze(0)
        self._self_collision_mask_cache[cache_key] = point_pair_mask
        return point_pair_mask

    def get_links_pc_weights(self, device=None, dtype=torch.float32, batch_size=None):
        if device is None:
            device = self.device
        packed_cache = self._get_packed_links_pc_cache(device=device, dtype=dtype)
        if packed_cache is None or packed_cache["weights"] is None:
            raise ValueError("Robot link point cloud weights are not loaded.")
        weights = packed_cache["weights"]
        if batch_size is not None:
            weights = weights.expand(batch_size, -1)
        return weights

    def _compute_packed_link_frame_matrices(self, q_batch, packed_cache):
        if q_batch.shape[-1] != self.dof:
            q_batch = q_rot6d_to_q_euler(q_batch)
        q_batch = torch.atleast_2d(q_batch)

        def _axis_and_angle_to_matrix_44_graph_safe(axis, theta):
            c = torch.cos(theta)
            one_minus_c = 1 - c
            s = torch.sin(theta)
            kx, ky, kz = torch.unbind(axis, -1)
            r00 = c + kx * kx * one_minus_c
            r01 = kx * ky * one_minus_c - kz * s
            r02 = kx * kz * one_minus_c + ky * s
            r10 = ky * kx * one_minus_c + kz * s
            r11 = c + ky * ky * one_minus_c
            r12 = ky * kz * one_minus_c - kx * s
            r20 = kz * kx * one_minus_c - ky * s
            r21 = kz * ky * one_minus_c + kx * s
            r22 = c + kz * kz * one_minus_c
            rot = torch.stack(
                [
                    torch.stack([r00, r01, r02], dim=-1),
                    torch.stack([r10, r11, r12], dim=-1),
                    torch.stack([r20, r21, r22], dim=-1),
                ],
                dim=-2,
            )
            batch_shape = axis.shape[:-1]
            mat44 = packed_cache["identity_44"].expand(*batch_shape, 4, 4).clone()
            mat44[..., :3, :3] = rot
            return mat44

        def _axis_and_d_to_pris_matrix_graph_safe(axis, d):
            batch_shape = axis.shape[:-1]
            mat44 = packed_cache["identity_44"].expand(*batch_shape, 4, 4).clone()
            mat44[..., :3, 3] = axis * d.unsqueeze(-1)
            return mat44

        batch_size = q_batch.shape[0]
        axes_expanded = packed_cache["axes"].unsqueeze(0).expand(batch_size, -1, -1)
        rev_jnt_transform = _axis_and_angle_to_matrix_44_graph_safe(axes_expanded, q_batch)
        pris_jnt_transform = _axis_and_d_to_pris_matrix_graph_safe(axes_expanded, q_batch)

        identity = packed_cache["identity_44"]
        all_transforms = torch.empty(
            batch_size,
            len(packed_cache["parent_local_indices"]),
            4,
            4,
            dtype=q_batch.dtype,
            device=q_batch.device,
        )
        for depth_group in packed_cache["depth_groups"]:
            parent_indices = depth_group["parent_local_indices_tensor"]
            if depth_group["is_root_group"]:
                parent_transform = identity.expand(batch_size, parent_indices.numel(), 4, 4)
            else:
                parent_transform = all_transforms.index_select(1, parent_indices)

            frame_transform = parent_transform @ depth_group["static_offsets"].unsqueeze(0)

            rev_positions = depth_group["rev_positions_tensor"]
            if rev_positions.numel() > 0:
                frame_transform[:, rev_positions] = (
                    frame_transform[:, rev_positions]
                    @ rev_jnt_transform.index_select(1, depth_group["rev_joint_indices_tensor"])
                )

            pris_positions = depth_group["pris_positions_tensor"]
            if pris_positions.numel() > 0:
                frame_transform[:, pris_positions] = (
                    frame_transform[:, pris_positions]
                    @ pris_jnt_transform.index_select(1, depth_group["pris_joint_indices_tensor"])
                )

            all_transforms.index_copy_(1, depth_group["local_indices_tensor"], frame_transform)

        return all_transforms.index_select(1, packed_cache["output_local_indices_tensor"])

    def get_batched_transformed_links_xyz(self, q_batch, return_weights=False, backend="torch"):
        if q_batch.dim() == 1:
            q_batch = q_batch.unsqueeze(0)

        B = q_batch.shape[0]
        if backend != "torch":
            raise ValueError("Only the 'torch' hand-points backend is supported.")

        packed_cache = self._get_packed_links_pc_cache(q_batch.device, q_batch.dtype)
        if packed_cache is None:
            raise ValueError("Robot link point cloud is not loaded.")

        se3_stack = self._compute_packed_link_frame_matrices(q_batch=q_batch, packed_cache=packed_cache)
        point_transforms = torch.index_select(
            se3_stack,
            1,
            packed_cache["point_link_indices"],
        )
        transformed_points = torch.einsum(
            "bpij,pj->bpi",
            point_transforms,
            packed_cache["points_homogeneous"],
        )[..., :3]

        if not return_weights:
            return transformed_points

        if packed_cache["weights"] is None:
            raise ValueError("Weights are not available for the cached robot point cloud.")
        return transformed_points, packed_cache["weights"].expand(B, -1)

    def get_transformed_links_pc(self, q=None, links_pc=None, return_weights=False):
        """
        Use robot link pc & q value to get point cloud.

        :param q: (6 + DOF,), joint values (euler representation)
        :param links_pc: {link_name: (N_link, 3)}, robot links pc dict, not None only for get_sampled_pc()
        :return: point cloud: (N, 4), with link index
        """
        if q is None:
            q = torch.zeros(self.dof, dtype=torch.float32, device=self.device)
        self.update_status(q)
        if links_pc is None:
            links_pc = self.links_pc
        
        all_pc_se3 = []
        all_weights = []
        for link_index, (link_name, link_pc) in enumerate(links_pc.items()):
            if not torch.is_tensor(link_pc):
                link_pc = torch.tensor(link_pc, dtype=torch.float32, device=q.device)
            n_link = link_pc.shape[0]
            se3 = self.frame_status[link_name].get_matrix()[0].to(q.device)
            homogeneous_tensor = torch.ones(n_link, 1, device=q.device)
            link_pc_homogeneous = torch.cat([link_pc.to(q.device), homogeneous_tensor], dim=1)
            link_pc_se3 = (link_pc_homogeneous @ se3.T)[:, :3]
            index_tensor = torch.full([n_link, 1], float(link_index), device=q.device)
            link_pc_se3_index = torch.cat([link_pc_se3, index_tensor], dim=1)
            all_pc_se3.append(link_pc_se3_index)
            if return_weights :
                w = self.links_pc_weights[link_name]
                all_weights.append(torch.as_tensor(w, dtype=torch.float32, device=q.device))

        all_pc_se3 = torch.cat(all_pc_se3, dim=0)
        if not return_weights:
            return all_pc_se3
        all_weights = torch.cat(all_weights, dim=0)
        return all_pc_se3, all_weights

    def get_sampled_pc(self, q=None, num_points=512):
        """
        :param q: (9 + DOF,), joint values (rot6d representation)
        :param num_points: int, number of sampled points
        :return: ((N, 3), list), sampled point cloud (numpy) & index
        """
        if q is None:
            q = self.get_canonical_q()
        sampled_pc = self.get_transformed_links_pc(q, self.vertices)
        return farthest_point_sampling(sampled_pc, num_points)

    def get_canonical_q(self):
        """Open-hand posture used for keypoint sampling and grasp initialization."""
        lower, upper = self.pk_chain.get_joint_limits()
        canonical_q = torch.tensor(lower) * 0.75 + torch.tensor(upper) * 0.25
        canonical_q[:6] = 0
        return canonical_q

    def initial_q_with_gs(
        self,
        gaussian_center,
        gaussian_normal,
        normal_shift=None,
        gaussian_idx=None,
    ):
        """
        Initialize q by placing the hand anchor at a Gaussian center shifted along its normal.
        """
        _, anchor_position, backward_world_axis = self._sample_gs_anchor(
            gaussian_center=gaussian_center,
            gaussian_normal=gaussian_normal,
            normal_shift=normal_shift,
            gaussian_idx=gaussian_idx,
        )
        q_initial = self.get_canonical_q().to(device=self.device, dtype=torch.float32)
        rotation_matrix = self._rotation_between_axes(
            self.gs_backward_axis.to(device=backward_world_axis.device, dtype=backward_world_axis.dtype),
            backward_world_axis,
        )
        roll = torch.rand((), dtype=rotation_matrix.dtype, device=rotation_matrix.device) * 2.0 * math.pi
        rotation_matrix = self._axis_angle_to_matrix(backward_world_axis, roll) @ rotation_matrix
        q_initial[3:6] = matrix_to_euler(rotation_matrix)
        return self._place_anchor_euler(q_initial, anchor_position)

    def get_initial_q(self, q, max_angle: float = math.pi / 6, to_rot6d=False):
        """
        Compute the robot initial joint value q based on the target grasp.
        Root translation is chosen so that the anchor link (e.g. wrist) is at origin.
        """

        if len(q) == self.dof:
            q = q_euler_to_q_rot6d(q)

        q_initial = q.clone()

        direction = -q_initial[:3] / torch.norm(q_initial[:3])
        angle = torch.tensor(random.uniform(0, max_angle), device=q.device)
        axis = torch.randn(3, device=q.device)
        axis -= torch.dot(axis, direction) * direction
        axis = axis / torch.norm(axis)

        random_rotation = axisangle_to_matrix(axis, angle).to(q.device)
        rotation_matrix = random_rotation @ rot6d_to_matrix(q_initial[3:9])
        q_initial[3:9] = matrix_to_rot6d(rotation_matrix)

        lower_joint_limits, upper_joint_limits = self.pk_chain.get_joint_limits()
        lower_joint_limits = torch.tensor(lower_joint_limits[6:], dtype=torch.float32, device=q.device)
        upper_joint_limits = torch.tensor(upper_joint_limits[6:], dtype=torch.float32, device=q.device)
        portion = random.uniform(0.65, 0.85)
        q_initial[9:] = lower_joint_limits * portion + upper_joint_limits * (1 - portion)

        q_initial = self._center_anchor_rot6d(q_initial)

        if not to_rot6d:
            q_initial = q_rot6d_to_q_euler(q_initial)

        return q_initial

    def get_trimesh_q(self, q):
        """ Return the hand trimesh object corresponding to the input joint value q. """
        self.update_status(q)

        scene = trimesh.Scene()
        for link_name in self.vertices:
            mesh_transform_matrix = self.frame_status[link_name].get_matrix()[0].cpu().numpy()
            scene.add_geometry(self.meshes[link_name].copy().apply_transform(mesh_transform_matrix))

        vertices = []
        faces = []
        vertex_offset = 0
        for geom in scene.geometry.values():
            if isinstance(geom, trimesh.Trimesh):
                vertices.append(geom.vertices)
                faces.append(geom.faces + vertex_offset)
                vertex_offset += len(geom.vertices)
        all_vertices = np.vstack(vertices)
        all_faces = np.vstack(faces)

        parts = {}
        for link_name in self.meshes:
            mesh_transform_matrix = self.frame_status[link_name].get_matrix()[0].cpu().numpy()
            part_mesh = self.meshes[link_name].copy().apply_transform(mesh_transform_matrix)
            parts[link_name] = part_mesh

        return_dict = {
            'visual': trimesh.Trimesh(vertices=all_vertices, faces=all_faces),
            'parts': parts
        }
        return return_dict

def create_hand_model(
    robot_name,
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    num_points=256,
    *, load_keypoints=True,
):
    json_path = os.path.join(ROOT_DIR, 'data/data_urdf/robot/urdf_assets_meta.json')


    urdf_assets_meta = json.load(open(json_path))

    urdf_path = os.path.join(ROOT_DIR, urdf_assets_meta['urdf_path'][robot_name])


    meshes_path = os.path.join(ROOT_DIR, urdf_assets_meta['meshes_path'][robot_name])
    links_pc_path = os.path.join(ROOT_DIR, f"data/PointCloud/robot/{robot_name}_{num_points}.pt")
    hand_model = HandModel(robot_name, urdf_path, meshes_path, links_pc_path if load_keypoints else None, device, num_points)


    return hand_model



