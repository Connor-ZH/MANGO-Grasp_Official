#!/usr/bin/env python3
"""Compute per-vertex contact probabilities from CMAP poses in the object frame."""
import os
import argparse
import json
import math
import random
from torch.utils.data import DataLoader, Dataset
from collections import defaultdict
import numpy as np
import torch
from tqdm import tqdm
import trimesh


import open3d as o3d

from mango.paths import ROOT, ROOT_DIR

from mango.kinematics.hand_model import create_hand_model


class ContactPoses(Dataset):
    """Sample CMAP poses uniformly across hands without requiring generated keypoints."""

    def __init__(self, robots, batch_size):
        folder = ROOT / "data/CMapDataset_filtered"
        objects = set(json.loads((folder / "split_train_validate_objects.json").read_text())["train"])
        rows = torch.load(folder / "cmap_dataset.pt", map_location="cpu", weights_only=True)["metadata"]
        self.robots = robots
        self.batch_size = batch_size
        self.poses = {r: [] for r in robots}
        for q, obj, robot in rows:
            if robot in self.poses and obj in objects:
                self.poses[robot].append((q, obj))
        if not all(self.poses.values()):
            raise ValueError("Every requested hand must have training grasps")

    def __len__(self):
        return math.ceil(sum(map(len, self.poses.values())) / self.batch_size)

    def __getitem__(self, index):
        robots = [random.choice(self.robots) for _ in range(self.batch_size)]
        poses = [random.choice(self.poses[r]) for r in robots]
        return {"robot_name": robots, "target_q": [q for q, _ in poses],
                "object_name": [name for _, name in poses]}


class SceneCache:
    def __init__(self, maxsize=256):
        self.maxsize = maxsize
        self._cache = {}
        self._order = []

    def get(self, mesh_path: str):
        if mesh_path in self._cache:
            self._order.remove(mesh_path)
            self._order.append(mesh_path)
            return self._cache[mesh_path]

        scene = self._build_scene(mesh_path)
        self._cache[mesh_path] = scene
        self._order.append(mesh_path)

        if len(self._order) > self.maxsize:
            old = self._order.pop(0)
            if old in self._cache:
                del self._cache[old]

        return scene

    @staticmethod
    def _build_scene(mesh_path: str):
        mesh_legacy = o3d.io.read_triangle_mesh(mesh_path)
        if mesh_legacy.is_empty():
            raise RuntimeError(f"Open3D failed to read mesh: {mesh_path}")

        mesh_legacy.remove_duplicated_vertices()
        mesh_legacy.remove_duplicated_triangles()
        mesh_legacy.remove_degenerate_triangles()
        mesh_legacy.remove_unreferenced_vertices()
        mesh_legacy.compute_vertex_normals()

        tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
        scene = o3d.t.geometry.RaycastingScene()
        _ = scene.add_triangles(tmesh)
        return scene


def _mesh_path_from_object_name(obj_name: str) -> str:
    dataset, name = obj_name.split("+")
    path = os.path.join(ROOT_DIR, "data", "data_urdf", "object", dataset, name, "coacd_allinone.obj")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return path


def _compute_signed_distance(scene, query_xyz_np: np.ndarray) -> np.ndarray:
    """
    query_xyz_np: (N, 3) float32 in SAME coordinate frame as the object mesh.
    returns: (N,) float32 signed distance. Negative = inside (penetration).
    """
    q = o3d.core.Tensor(query_xyz_np.astype(np.float32), dtype=o3d.core.Dtype.Float32)
    sdf = scene.compute_signed_distance(q)  # (N,)
    return sdf.numpy()


def save_heatmap_ply(path, mesh, values):
    values = np.clip(values, 0.0, 1.0)
    c = (values[:, None] * 255.0).astype(np.uint8)
    c = np.repeat(c, 4, axis=1)
    c[:, 3] = 255
    mesh_copy = mesh.copy()
    mesh_copy.visual.vertex_colors = c
    mesh_copy.export(path)


@torch.inference_mode()
def build_heatmaps_direct_sdf(
    dataloader,
    robot_names,
    out_dir,
    contact_eps_m: float,
    max_penetration_m: float,
    max_batches: int = -1,
    scene_cache_size: int = 256,
):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device} (Penetration-aware SDF contact)")

    scene_cache = SceneCache(maxsize=scene_cache_size)
    mesh_path_cache = {}

    print("Initializing Hand Models...")
    cache = {}
    hand_models = {}

    for rname in robot_names:
        hand = create_hand_model(rname, device=device, num_points=256, load_keypoints=False)
        hand_models[rname] = hand

        valid_links = sorted(list(hand.meshes.keys()))
        gpu_meshes = {}
        link_info = {}
        total_verts = 0

        for ln in valid_links:
            v_cpu = hand.meshes[ln].vertices
            v_gpu = torch.tensor(v_cpu, dtype=torch.float32, device=device)
            gpu_meshes[ln] = v_gpu

            link_info[ln] = {"start": total_verts, "count": int(v_gpu.shape[0])}
            total_verts += int(v_gpu.shape[0])

        cache[rname] = {
            "counts": torch.zeros(total_verts, dtype=torch.int64, device=device),
            "totals": 0,
            "link_info": link_info,
            "valid_links": valid_links,
            "gpu_meshes": gpu_meshes,
            "ref_parts": None,
        }
    print(f"\nComputing Penetration-aware Contacts:")
    print(f"  contact rule: sdf <= eps (includes sdf<0 penetration)")
    print(f"  eps = {contact_eps_m} m, max_penetration = {max_penetration_m} m")

    for bi, batch in enumerate(tqdm(dataloader)):
        if max_batches > 0 and bi >= max_batches:
            break

        q_list = batch["target_q"]
        rnames = batch["robot_name"]
        obj_names = batch["object_name"]

        groups = defaultdict(list)
        for i, rn in enumerate(rnames):
            groups[str(rn)].append(i)

        for rname, idxs in groups.items():
            hand = hand_models[rname]
            c = cache[rname]

            curr_qs = [q_list[i] for i in idxs]
            curr_obj_names = [obj_names[i] for i in idxs]

            q_batch = torch.stack([torch.as_tensor(q) for q in curr_qs]).to(
                device=device, dtype=torch.float32
            )
            B_sub = int(q_batch.shape[0])

            if c["ref_parts"] is None:
                ret = hand.get_trimesh_q(q_batch[0])
                c["ref_parts"] = {k: v.copy() for k, v in ret["parts"].items()}

            hand.update_status(q_batch)

            scene_list = []
            for object_name in curr_obj_names:
                if object_name not in mesh_path_cache:
                    mesh_path_cache[object_name] = _mesh_path_from_object_name(object_name)
                scene_list.append(scene_cache.get(mesh_path_cache[object_name]))

            v_world_parts = []
            for ln in c["valid_links"]:

                tf_mat = hand.frame_status[ln].get_matrix().to(device)  # (B,4,4)

                v_local = c["gpu_meshes"][ln]
                R = tf_mat[:, :3, :3]
                t = tf_mat[:, :3, 3].unsqueeze(1)
                v_world = torch.einsum("bij,nj->bni", R, v_local) + t  # (B,Nv,3)
                v_world_parts.append(v_world)

            v_world_all = torch.cat(v_world_parts, dim=1)  # (B,total_verts,3)
            v_world_all_cpu = v_world_all.detach().cpu().numpy().astype(np.float32, copy=False)
            contact_sum = torch.zeros_like(c["counts"])

            for b in range(B_sub):
                pts = v_world_all_cpu[b]

                sdf = _compute_signed_distance(scene_list[b], pts)
                # Signed distances are negative inside the mesh.
                cm = (sdf <= contact_eps_m) & (sdf >= -max_penetration_m)
                contact_sum += torch.from_numpy(cm.astype(np.int64, copy=False)).to(device=device)

            c["counts"] += contact_sum

            c["totals"] += B_sub

    print("\nSaving Results...")
    for rname, c in cache.items():
        if c["ref_parts"] is None:
            raise RuntimeError(f"No contact samples for {rname}")

        totals = max(1, int(c["totals"]))
        counts_cpu = c["counts"].cpu().numpy()
        p_raw = (counts_cpu / float(totals)).astype(np.float32)
        if p_raw.max() <= 0:
            raise ValueError(f"No contacts recorded for {rname}")
        p_norm = p_raw / p_raw.max()

        all_verts = []
        all_faces = []
        v_offset = 0

        for ln in c["valid_links"]:
            mesh = c["ref_parts"][ln]
            all_verts.append(mesh.vertices)
            all_faces.append(mesh.faces + v_offset)
            v_offset += mesh.vertices.shape[0]

        full_mesh = trimesh.Trimesh(vertices=np.vstack(all_verts), faces=np.vstack(all_faces), process=False)

        if len(p_norm) != len(full_mesh.vertices):
            raise RuntimeError(
                f"[{rname}] Vertex mismatch: p_norm={len(p_norm)} vs mesh_verts={len(full_mesh.vertices)}.\n"
                f"This usually means get_trimesh_q() returned different vertex counts than hand.meshes cache."
            )

        ply_path = os.path.join(out_dir, f"{rname}_mesh_contact_heatmap_sdf.ply")
        save_heatmap_ply(ply_path, full_mesh, p_norm)

        npz_path = os.path.join(out_dir, f"{rname}_mesh_contact_heatmap_sdf.npz")
        np.savez_compressed(
            npz_path,
            p_contact=p_norm,
            p_raw=p_raw,
            counts=counts_cpu,
            total_grasps=totals,
            link_info=c["link_info"],
            contact_eps_m=float(contact_eps_m),
            max_penetration_m=float(max_penetration_m),
        )
        print(f"[{rname}] Saved: {npz_path} (Max Prob: {float(p_norm.max()):.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_names", type=str, default="allegro,barrett,shadowhand")
    parser.add_argument("--contact_eps_m", type=float, default=0.005, help="Outside near-touch threshold (meters). sdf <= eps => contact.")
    parser.add_argument("--max_penetration_m", type=float, default=0.02, help="Clamp: ignore sdf < -max_penetration_m (meters).")
    parser.add_argument("--out_dir", type=str, default="output/contact_heatmaps_sdf")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=-1)
    parser.add_argument("--scene_cache_size", type=int, default=256)
    args = parser.parse_args()

    poses = ContactPoses(args.robot_names.split(","), batch_size=32)
    train_loader = DataLoader(poses, batch_size=None, num_workers=args.num_workers)

    build_heatmaps_direct_sdf(
        train_loader,
        args.robot_names.split(","),
        args.out_dir,
        args.contact_eps_m,
        args.max_penetration_m,
        max_batches=args.max_batches,
        scene_cache_size=args.scene_cache_size,
    )


if __name__ == "__main__":
    main()
