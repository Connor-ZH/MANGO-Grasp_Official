from isaacgym import gymapi
from isaacgym import gymtorch

import time
import numpy as np
import torch


class IsaacValidator:
    def __init__(
        self,
        robot_name,
        joint_orders,
        batch_size,
        gpu=0,
        use_gui=False,
        robot_friction=3.,
        object_friction=3.,
        steps_per_sec=100,
        grasp_step=100,
        debug_interval=0.01
    ):
        self.gym = gymapi.acquire_gym()

        self.robot_name = robot_name
        self.joint_orders = joint_orders
        self.batch_size = batch_size
        self.gpu = gpu
        self.robot_friction = robot_friction
        self.object_friction = object_friction
        self.steps_per_sec = steps_per_sec
        self.grasp_step = grasp_step
        self.debug_interval = debug_interval

        self.envs = []
        self.robot_handles = []
        self.object_handles = []
        self.robot_asset = None
        self.object_assets = []
        self.object_asset = None
        self.rigid_body_num = None
        self.robot_rigid_body_num = None
        self.object_rigid_body_num = None
        self.object_force = None
        self.urdf2isaac_order = None
        self.isaac2urdf_order = None

        self.hand_rigid_body_sets = []
        self.obj_rigid_body_sets = []

        self.sim_params = gymapi.SimParams()
        # set common parameters
        self.sim_params.dt = 1 / steps_per_sec
        self.sim_params.substeps = 2
        self.sim_params.gravity = gymapi.Vec3(0.0, 0.0, 0.0)
        # set PhysX-specific parameters
        self.sim_params.physx.use_gpu = True
        self.sim_params.physx.solver_type = 1
        self.sim_params.physx.num_position_iterations = 16
        self.sim_params.physx.num_velocity_iterations = 0
        self.sim_params.physx.rest_offset = 0.0
        self.sim_params.physx.contact_offset = 0.001

        self.sim = self.gym.create_sim(self.gpu, self.gpu, gymapi.SIM_PHYSX, self.sim_params)
        self._rigid_body_states = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self._dof_states = self.gym.acquire_dof_state_tensor(self.sim)

        self.viewer = None
        if use_gui:
            self.has_viewer = True
            self.camera_props = gymapi.CameraProperties()
            self.camera_props.width = 1920
            self.camera_props.height = 1080
            self.camera_props.use_collision_geometry = True
            self.viewer = self.gym.create_viewer(self.sim, self.camera_props)
            self.gym.viewer_camera_look_at(self.viewer, None, gymapi.Vec3(1, 0, 0), gymapi.Vec3(0, 0, 0))
        else:
            self.has_viewer = False

        self.robot_asset_options = gymapi.AssetOptions()
        self.robot_asset_options.disable_gravity = True
        self.robot_asset_options.fix_base_link = True
        self.robot_asset_options.collapse_fixed_joints = True

        self.object_asset_options = gymapi.AssetOptions()
        self.object_asset_options.override_com = True
        self.object_asset_options.override_inertia = True
        self.object_asset_options.density = 500
        self.object_asset_options.vhacd_enabled = True
        self.object_asset_options.vhacd_params.resolution = 900000

        self.sim_params.physx.default_buffer_size_multiplier = 5.0

        self.sim_params.physx.max_gpu_contact_pairs = 8 * 1024 * 1024

    def set_asset(self, robot_path, robot_file, object_path, object_file):
        self.robot_asset = self.gym.load_asset(self.sim, robot_path, robot_file, self.robot_asset_options)
        self.robot_rigid_body_num = self.gym.get_asset_rigid_body_count(self.robot_asset)
        if self.robot_rigid_body_num <= 0:
            raise ValueError(
                f"Failed to load robot asset '{robot_file}' from '{robot_path}': "
                f"rigid body count is {self.robot_rigid_body_num}."
            )

        if isinstance(object_file, (list, tuple)):
            object_files = list(object_file)
            if len(object_files) not in (1, self.batch_size):
                raise ValueError(
                    f"Expected one object asset or one per env, got {len(object_files)} files "
                    f"for batch_size={self.batch_size}."
                )
        else:
            object_files = [object_file]

        object_asset_cache = {}
        self.object_assets = []
        object_rigid_body_counts = []
        for current_object_file in object_files:
            if current_object_file not in object_asset_cache:
                object_asset_cache[current_object_file] = self.gym.load_asset(
                    self.sim,
                    object_path,
                    current_object_file,
                    self.object_asset_options
                )
            object_asset = object_asset_cache[current_object_file]
            self.object_assets.append(object_asset)
            object_rigid_body_count = self.gym.get_asset_rigid_body_count(object_asset)
            if object_rigid_body_count <= 0:
                raise ValueError(
                    f"Failed to load object asset '{current_object_file}' from '{object_path}': "
                    f"rigid body count is {object_rigid_body_count}."
                )
            object_rigid_body_counts.append(object_rigid_body_count)

        if len(set(object_rigid_body_counts)) != 1:
            raise ValueError(
                "Batched multi-object Isaac validation requires all object assets to have "
                f"the same rigid body count, got {object_rigid_body_counts}."
            )

        self.object_asset = self.object_assets[0]
        self.object_rigid_body_num = object_rigid_body_counts[0]
        self.rigid_body_num = self.robot_rigid_body_num + self.object_rigid_body_num

    def create_envs(self):
        for env_idx in range(self.batch_size):
            env = self.gym.create_env(
                self.sim,
                gymapi.Vec3(-1, -1, -1),
                gymapi.Vec3(1, 1, 1),
                int(self.batch_size ** 0.5)
            )
            self.envs.append(env)

            if self.has_viewer:
                x_axis_dir = np.array([0, 0, 0, 1, 0, 0], dtype=np.float32)
                x_axis_color = np.array([1, 0, 0], dtype=np.float32)
                self.gym.add_lines(self.viewer, env, 1, x_axis_dir, x_axis_color)
                y_axis_dir = np.array([0, 0, 0, 0, 1, 0], dtype=np.float32)
                y_axis_color = np.array([0, 1, 0], dtype=np.float32)
                self.gym.add_lines(self.viewer, env, 1, y_axis_dir, y_axis_color)
                z_axis_dir = np.array([0, 0, 0, 0, 0, 1], dtype=np.float32)
                z_axis_color = np.array([0, 0, 1], dtype=np.float32)
                self.gym.add_lines(self.viewer, env, 1, z_axis_dir, z_axis_color)

            object_asset = self.object_assets[env_idx] if len(self.object_assets) == self.batch_size else self.object_asset
            object_handle = self.gym.create_actor(
                env,
                object_asset,
                gymapi.Transform(),
                f'object_{env_idx}',
                env_idx
            )
            self.object_handles.append(object_handle)

            object_shape_properties = self.gym.get_actor_rigid_shape_properties(env, object_handle)
            for i in range(len(object_shape_properties)):
                object_shape_properties[i].friction = self.object_friction
            self.gym.set_actor_rigid_shape_properties(env, object_handle, object_shape_properties)

            robot_handle = self.gym.create_actor(
                env,
                self.robot_asset,
                gymapi.Transform(),
                f'robot_{env_idx}',
                env_idx
            )
            self.robot_handles.append(robot_handle)

            robot_properties = self.gym.get_actor_dof_properties(env, robot_handle)
            robot_properties["driveMode"].fill(gymapi.DOF_MODE_POS)
            robot_properties["stiffness"].fill(1000)
            robot_properties["damping"].fill(0)
            self.gym.set_actor_dof_properties(env, robot_handle, robot_properties)

            object_shape_properties = self.gym.get_actor_rigid_shape_properties(env, robot_handle)
            for i in range(len(object_shape_properties)):
                object_shape_properties[i].friction = self.robot_friction
            self.gym.set_actor_rigid_shape_properties(env, robot_handle, object_shape_properties)

            obj_body_count = self.gym.get_actor_rigid_body_count(env, object_handle)
            obj_indices = [self.gym.get_actor_rigid_body_index(env, object_handle, i, gymapi.DOMAIN_ENV)
                           for i in range(obj_body_count)]
            self.obj_rigid_body_sets.append(set(obj_indices))

            robot_body_count = self.gym.get_actor_rigid_body_count(env, robot_handle)
            hand_indices = [self.gym.get_actor_rigid_body_index(env, robot_handle, i, gymapi.DOMAIN_ENV)
                            for i in range(robot_body_count)]
            self.hand_rigid_body_sets.append(set(hand_indices))

        object_force = []
        for env, object_handle in zip(self.envs, self.object_handles):
            obj_property = self.gym.get_actor_rigid_body_properties(env, object_handle)
            if len(obj_property) != self.object_rigid_body_num:
                raise ValueError(
                    "Batched multi-object Isaac validation got inconsistent object rigid body counts "
                    f"inside env creation: expected {self.object_rigid_body_num}, got {len(obj_property)}."
                )
            object_force.append(0.5 * 9.81 * obj_property[0].mass)
        self.object_force = torch.tensor(object_force, dtype=torch.float32)

        self.urdf2isaac_order = np.zeros(len(self.joint_orders), dtype=np.int32)
        self.isaac2urdf_order = np.zeros(len(self.joint_orders), dtype=np.int32)
        for urdf_idx, joint_name in enumerate(self.joint_orders):
            isaac_idx = self.gym.find_actor_dof_index(self.envs[0], self.robot_handles[0], joint_name, gymapi.DOMAIN_ACTOR)
            self.urdf2isaac_order[isaac_idx] = urdf_idx
            self.isaac2urdf_order[urdf_idx] = isaac_idx

    def set_actor_pose_dof(self, q):
        self.gym.prepare_sim(self.sim)

        _root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        root_state = gymtorch.wrap_tensor(_root_state)
        root_state[:] = torch.tensor([0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
        self.gym.set_actor_root_state_tensor(self.sim, _root_state)

        outer_q, inner_q = q, q
        for env_idx in range(len(self.envs)):
            env = self.envs[env_idx]
            robot_handle = self.robot_handles[env_idx]

            dof_states_initial = self.gym.get_actor_dof_states(env, robot_handle, gymapi.STATE_ALL).copy()
            dof_states_initial['pos'] = outer_q[env_idx, self.urdf2isaac_order]
            self.gym.set_actor_dof_states(env, robot_handle, dof_states_initial, gymapi.STATE_ALL)

            dof_states_target = self.gym.get_actor_dof_states(env, robot_handle, gymapi.STATE_ALL).copy()
            dof_states_target['pos'] = inner_q[env_idx, self.urdf2isaac_order]
            self.gym.set_actor_dof_position_targets(env, robot_handle, dof_states_target["pos"])

    def run_sim(self):

        for step in range(self.grasp_step):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)

            if self.has_viewer:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                t = time.time()
                while time.time() - t < self.debug_interval:
                    self.gym.step_graphics(self.sim)
                    self.gym.draw_viewer(self.viewer, self.sim, render_collision=True)

        force_tensor = torch.zeros([len(self.envs), self.rigid_body_num, 3])
        x_pos_force = force_tensor.clone()
        x_pos_force[:, 0, 0] = self.object_force
        x_neg_force = force_tensor.clone()
        x_neg_force[:, 0, 0] = -self.object_force
        y_pos_force = force_tensor.clone()
        y_pos_force[:, 0, 1] = self.object_force
        y_neg_force = force_tensor.clone()
        y_neg_force[:, 0, 1] = -self.object_force
        z_pos_force = force_tensor.clone()
        z_pos_force[:, 0, 2] = self.object_force
        z_neg_force = force_tensor.clone()
        z_neg_force[:, 0, 2] = -self.object_force
        force_list = [x_pos_force, y_pos_force, z_pos_force, x_neg_force, y_neg_force, z_neg_force]

        for step in range(self.steps_per_sec * 6):
            self.gym.apply_rigid_body_force_tensors(self.sim,
                                                    gymtorch.unwrap_tensor(force_list[step // self.steps_per_sec]),
                                                    None,
                                                    gymapi.ENV_SPACE)
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)

            if self.has_viewer:
                if self.gym.query_viewer_has_closed(self.viewer):
                    break
                t = time.time()
                while time.time() - t < self.debug_interval:
                    self.gym.step_graphics(self.sim)
                    self.gym.draw_viewer(self.viewer, self.sim, render_collision=True)

        contact_success_list = []
        for i, env in enumerate(self.envs):
            contacts = self.gym.get_env_rigid_contacts(env)
            flag = False
            for contact in contacts:
                body0 = contact['body0']
                body1 = contact['body1']

                if (body0 in self.hand_rigid_body_sets[i]) and (body1 in self.obj_rigid_body_sets[i]):
                    flag = True
                    break
                if (body1 in self.hand_rigid_body_sets[i]) and (body0 in self.obj_rigid_body_sets[i]):
                    flag = True
                    break
            contact_success_list.append(flag)

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        # Each environment starts with the object at its origin. Keep both final
        # poses in that frame, with object translation in metres and quaternion xyzw.
        states = gymtorch.wrap_tensor(self._rigid_body_states)
        object_pose = states[::self.rigid_body_num, :7].cpu().clone()
        self.gym.refresh_dof_state_tensor(self.sim)
        dof_states = gymtorch.wrap_tensor(self._dof_states).reshape(len(self.envs), -1, 2)
        q_isaac = dof_states[:, self.isaac2urdf_order, 0].cpu().clone()
        return torch.tensor(contact_success_list, dtype=torch.bool), q_isaac, object_pose

    def destroy(self):
        for env in self.envs:
            self.gym.destroy_env(env)
        self.gym.destroy_sim(self.sim)
        if self.has_viewer:
            self.gym.destroy_viewer(self.viewer)
        del self.gym
