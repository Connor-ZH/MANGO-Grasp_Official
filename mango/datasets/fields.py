"""Batches shared by CMAP and MultiGripperGrasp evaluation."""
import torch
from mango.geometry.gaussians import extract_saved_3dgs_ply


def load_object(path, count):
    gs = extract_saved_3dgs_ply(path)
    if len(gs["pos"]) != count:
        raise ValueError(f"Expected {count} Gaussians in {path}")
    return gs


def evaluation_batch(hand, robot_name, object_name, gs, batch_size):
    initial = torch.stack([
        hand.initial_q_with_gs(gaussian_center=gs["pos"], gaussian_normal=gs["normal"])
        for _ in range(batch_size)
    ])
    points = torch.stack([hand.get_transformed_links_pc(q)[:, :3] for q in initial])
    return dict(robot_name=robot_name, object_name=object_name, initial_q=initial,
                robot_pc=points, gaussian_center=gs["pos"].repeat(batch_size, 1, 1),
                gaussian_scale=gs["scales"].repeat(batch_size, 1, 1),
                gaussian_rot=gs["rot"].repeat(batch_size, 1, 1),
                gaussian_normal=gs["normal"].repeat(batch_size, 1, 1))
