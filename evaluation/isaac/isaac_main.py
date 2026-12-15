import os
import sys
import json
import argparse

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mango.paths import ROOT_DIR

from evaluation.isaac.isaac_validator import IsaacValidator  # IsaacGym must be imported before PyTorch
from mango.kinematics.hand_model import create_hand_model

import torch


def get_object_asset(root_dir: str, data_urdf_path: str, object_name: str):
    if not object_name.startswith("google_scan+"):
        object_name_split = object_name.split('+')
        object_asset_root = os.path.join(data_urdf_path, 'object')
        object_urdf_path = f'{object_name_split[0]}/{object_name_split[1]}/coacd_decomposed_object_one_link.urdf'
    else:
        google_object_name = object_name.split('+', 1)[-1]
        object_asset_root = os.path.join(root_dir, 'data', 'google_obj')
        object_urdf_path = f'{google_object_name}.urdf'
    return object_asset_root, object_urdf_path


def isaac_main(
    robot_name: str,
    object_name: str,
    batch_size: int,
    q_batch: torch.Tensor,
    gpu: int = 0,
    use_gui: bool = False
):
    """Simulate one candidate per environment and return success flags and joint values."""
    if use_gui:
        gpu = 0

    data_urdf_path = os.path.join(ROOT_DIR, 'data/data_urdf')
    urdf_assets_meta = json.load(open(os.path.join(data_urdf_path, 'robot/urdf_assets_meta.json')))
    robot_urdf_path = urdf_assets_meta['urdf_path'][robot_name]
    if isinstance(object_name, (list, tuple)):
        object_asset_roots = []
        object_urdf_paths = []
        for current_object_name in object_name:
            object_asset_root, object_urdf_path = get_object_asset(ROOT_DIR, data_urdf_path, current_object_name)
            object_asset_roots.append(object_asset_root)
            object_urdf_paths.append(object_urdf_path)
        if len(set(object_asset_roots)) != 1:
            raise ValueError(f"Batched object validation requires one object asset root, got {set(object_asset_roots)}.")
        object_asset_root = object_asset_roots[0]
        object_urdf_path = object_urdf_paths
    else:
        object_asset_root, object_urdf_path = get_object_asset(ROOT_DIR, data_urdf_path, object_name)
    hand = create_hand_model(robot_name, load_keypoints=False)
    joint_orders = hand.get_joint_orders()

    simulator = IsaacValidator(
        robot_name=robot_name,
        joint_orders=joint_orders,
        batch_size=batch_size,
        gpu=gpu,
        use_gui=use_gui
    )
    print("[Isaac] IsaacValidator is created.")

    simulator.set_asset(
        robot_path=os.path.join(data_urdf_path, 'robot'),
        robot_file=Path(robot_urdf_path).relative_to('data/data_urdf/robot').as_posix(),
        object_path=object_asset_root,
        object_file=object_urdf_path
    )
    simulator.create_envs()
    print("[Isaac] IsaacValidator preparation is done.")

    if q_batch.shape != (batch_size, len(joint_orders)):
        raise ValueError(f"Invalid joint batch for {robot_name}: {q_batch.shape}")
    simulator.set_actor_pose_dof(q_batch.to(torch.device('cpu')))
    success, q_isaac, object_pose = simulator.run_sim()
    simulator.destroy()

    return success, q_isaac, object_pose


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot_name', type=str, required=True)
    parser.add_argument('--object_name', type=str)
    parser.add_argument('--object_names_file', type=str)
    parser.add_argument('--batch_size', type=int, required=True)
    parser.add_argument('--q_file', type=str, required=True)
    parser.add_argument('--ret_file', type=str, required=True)
    parser.add_argument('--gpu', default=0, type=int)
    parser.add_argument('--use_gui', action='store_true')
    args = parser.parse_args()

    print(f'GPU: {args.gpu}')
    if args.object_names_file is not None:
        object_name = json.load(open(args.object_names_file))
    elif args.object_name is not None:
        object_name = args.object_name
    else:
        raise ValueError("Either --object_name or --object_names_file is required.")
    q_batch = torch.load(args.q_file, map_location=f'cpu')
    success, q_isaac, object_pose = isaac_main(
        robot_name=args.robot_name,
        object_name=object_name,
        batch_size=args.batch_size,
        q_batch=q_batch,
        gpu=args.gpu,
        use_gui=args.use_gui
    )

    torch.save({"success": success, "q_isaac": q_isaac, "object_pose": object_pose}, args.ret_file)
