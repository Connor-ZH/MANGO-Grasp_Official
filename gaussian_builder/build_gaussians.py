#!/usr/bin/env python3
"""Render a mesh, fit Gaussians, adjust their count and refine the surface normals."""
import json
import os
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import trimesh
from PIL import Image
import torch
from scipy.spatial import cKDTree
from plyfile import PlyData, PlyElement


NERFSTUDIO = Path(__file__).resolve().parents[1] / "third_party" / "nerfstudio"
PNG_COMPRESS_LEVEL = 1
IMAGE_CACHE_WORKERS = 4
IMAGE_WRITE_WORKERS = 4
NUM_VIEWS = 800
RESOLUTION = (800, 800)
CAMERA_FOV = np.pi / 3.0
FILL_FRACTION = 0.9
N_INIT_POINTS = 768

MIN_CAM_DIST_FACTOR = 1.2
MAX_CAM_DIST_FACTOR = 10.0
NEAR_PLANE_FACTOR = 0.01
FAR_PLANE_FACTOR = 20.0

TARGET_GS = 256
FAST_ITERS = 3000

DISC_THICKNESS = 0.002

PRUNE_DIST_SIGMA = 3.0
PRUNE_DIST_MIN_THRESH = 0.0

PRUNE_TINY_LONGEST_THRESH = 0.006

# Sparse point completion for the N < K case.
SPARSE_PC_FILENAME = "sparse_pc.ply"
SPARSE_PC_COVERAGE_FACTOR = 1.50       # coverage radius = factor * median(max_axis_radius)
SPARSE_PC_SMALL_BALL_FACTOR = 0.35     # new radius = factor * median(max_axis_radius)
SPARSE_PC_MIN_RADIUS = 5e-4
SPARSE_PC_MIN_SEPARATION_FACTOR = 0.75
NEW_POINT_OPACITY = 0.05
PHASE1_EXPORT_SUBDIR = "phase1"

PHASE1_MATCH_WARN_THRESH = 1e-3


def set_seed(seed: int, deterministic: bool = True) -> None:
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_fibonacci_sphere_dirs(samples: int = 1) -> np.ndarray:
    points = []
    phi = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(samples):
        y = 0.0 if samples == 1 else 1 - (i / float(samples - 1)) * 2
        radius_at_y = np.sqrt(max(0.0, 1 - y * y))
        theta = phi * i
        points.append(np.array([np.cos(theta) * radius_at_y, y, np.sin(theta) * radius_at_y]))
    return np.stack(points, axis=0)


def look_at(eye, center, up):
    eye = np.asarray(eye, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    z_axis = eye - center
    z_norm = np.linalg.norm(z_axis)
    z_axis = z_axis / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

    x_axis = np.cross(up, z_axis)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        new_up = np.array([0.0, 0.0, 1.0]) if np.abs(z_axis[1]) > 0.99 else np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(new_up, z_axis)
        x_norm = np.linalg.norm(x_axis)
    x_axis = x_axis / x_norm

    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = eye
    return mat


def compute_mesh_center_and_radius(mesh: trimesh.Trimesh):
    bbox_center = (mesh.bounds[0] + mesh.bounds[1]) / 2.0
    radius = float(np.max(np.linalg.norm(mesh.vertices - bbox_center, axis=1)))
    return bbox_center, max(radius, 1e-6)


def compute_camera_distance(object_radius: float, fill_fraction: float, fov: float) -> float:
    alpha = float(np.clip(fill_fraction, 0.3, 0.95))
    desired_angle = alpha * fov / 2.0
    return float(
        np.clip(
            object_radius / np.tan(max(desired_angle, 1e-3)),
            object_radius * MIN_CAM_DIST_FACTOR,
            object_radius * MAX_CAM_DIST_FACTOR,
        )
    )


def compute_vertex_curvature(mesh) -> np.ndarray:
    """Absolute discrete Gaussian curvature over a 5 mm neighborhood."""
    from trimesh.curvature import discrete_gaussian_curvature_measure

    values = discrete_gaussian_curvature_measure(mesh, mesh.vertices, radius=0.005)
    return np.abs(np.asarray(values, dtype=np.float32))


def save_curvature_weighted_pc(mesh, out_dir, filename: str = "sparse_pc.ply", n_points: int = 724) -> str:
    vc = compute_vertex_curvature(mesh)
    weights = vc[mesh.faces].mean(axis=1) + 0.1
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, face_weight=weights)
    out_path = os.path.join(out_dir, filename)
    with open(out_path, "w") as f:
        f.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n"
        )
        for p in pts:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")
    return filename


def _save_synthetic_frame(dataset_dir: str, frame_index: int, color: np.ndarray, depth: np.ndarray) -> None:
    """Resize and save one rendered frame with its depth map."""
    H, W = RESOLUTION[1], RESOLUTION[0]
    depth_2x = depth.astype(np.float32)
    depth_down = depth_2x.reshape(H, 2, W, 2).mean(axis=(1, 3))

    img_pil = Image.fromarray(color).resize(RESOLUTION, Image.Resampling.LANCZOS)
    mask_pil = Image.fromarray((depth_down > 0).astype(np.uint8) * 255).resize(
        RESOLUTION, Image.Resampling.LANCZOS
    )
    color_down = np.array(img_pil)
    mask_down = (np.array(mask_pil) > 127).astype(np.uint8)

    images_dir = os.path.join(dataset_dir, "images")
    np.save(os.path.join(images_dir, f"frame_{frame_index:04d}_depth.npy"), depth_down)
    np.save(os.path.join(images_dir, f"frame_{frame_index:04d}_mask.npy"), mask_down)
    Image.fromarray(np.dstack((color_down, mask_down * 255))).save(
        os.path.join(images_dir, f"frame_{frame_index:04d}.png"),
        compress_level=PNG_COMPRESS_LEVEL,
    )


def generate_synthetic_data(mesh_path: str, dataset_dir: str) -> None:
    import pyrender
    os.makedirs(os.path.join(dataset_dir, "images"), exist_ok=False)

    mesh_basename = os.path.basename(mesh_path)
    shutil.copy2(mesh_path, os.path.join(dataset_dir, mesh_basename))

    raw_mesh = trimesh.load(mesh_path, force="mesh")
    mesh = trimesh.Trimesh(vertices=raw_mesh.vertices.copy(), faces=raw_mesh.faces.copy(), process=False)
    bbox_center, object_radius = compute_mesh_center_and_radius(mesh)
    pc_filename = save_curvature_weighted_pc(mesh, dataset_dir, n_points=N_INIT_POINTS)

    normals = mesh.vertex_normals
    normal_colors = ((normals + 1.0) / 2.0 * 255).astype(np.uint8)
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.column_stack((normal_colors, np.full(len(normal_colors), 255, dtype=np.uint8))),
    )
    pyr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=True)

    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[1.0, 1.0, 1.0])
    scene.add(pyr_mesh)

    camera_distance = compute_camera_distance(object_radius, FILL_FRACTION, CAMERA_FOV)
    camera = pyrender.PerspectiveCamera(
        yfov=CAMERA_FOV,
        znear=max(object_radius * NEAR_PLANE_FACTOR, 1e-4),
        zfar=max(object_radius * FAR_PLANE_FACTOR, camera_distance + object_radius * 2.0),
    )
    camera_positions = bbox_center[None, :] + get_fibonacci_sphere_dirs(samples=NUM_VIEWS) * camera_distance

    fx = fy = RESOLUTION[0] / (2 * np.tan(CAMERA_FOV / 2))
    cx, cy = RESOLUTION[0] / 2.0, RESOLUTION[1] / 2.0

    transforms = {
        "camera_angle_x": float(CAMERA_FOV),
        "camera_angle_y": float(CAMERA_FOV),
        "fl_x": float(fx),
        "fl_y": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "w": int(RESOLUTION[0]),
        "h": int(RESOLUTION[1]),
        "ply_file_path": pc_filename,
        "mesh_file_path": mesh_basename,
        "frames": [],
    }

    render_res = (RESOLUTION[0] * 2, RESOLUTION[1] * 2)
    renderer = pyrender.OffscreenRenderer(*render_res)
    try:
        # Render on the OpenGL thread and bound the number of pending writes.
        with ThreadPoolExecutor(max_workers=IMAGE_WRITE_WORKERS) as writer:
            pending = deque()
            for i, pos in enumerate(camera_positions):
                if len(pending) >= 2 * IMAGE_WRITE_WORKERS:
                    pending.popleft().result()

                c2w = look_at(pos, bbox_center, np.array([0.0, 1.0, 0.0]))
                cam_node = scene.add(camera, pose=c2w)
                try:
                    color, depth = renderer.render(scene)
                finally:
                    scene.remove_node(cam_node)

                # Own the buffers even if a renderer reuses its arrays on the next frame.
                pending.append(writer.submit(
                    _save_synthetic_frame, dataset_dir, i,
                    color.copy(order="K"), depth.copy(order="K"),
                ))
                transforms["frames"].append(
                    {
                        "file_path": f"images/frame_{i:04d}.png",
                        "transform_matrix": c2w.tolist(),
                        "depth_file_path": f"images/frame_{i:04d}_depth.npy",
                        "depth_mask_path": f"images/frame_{i:04d}_mask.npy",
                    }
                )

            for future in pending:
                future.result()
    finally:
        renderer.delete()

    with open(os.path.join(dataset_dir, "transforms.json"), "w") as f:
        json.dump(transforms, f, indent=4)
    print("[DONE] Data generation complete.")


def _train(method, iterations, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(NERFSTUDIO), env.get("PYTHONPATH"))))
    subprocess.run([
        sys.executable, "-m", "nerfstudio.scripts.train", method,
        "--max-num-iterations", str(iterations),
        "--vis", "none",
        "--logging.profiler", "none",
        "--logging.local-writer.enable", "False",
        "--steps-per-eval-batch", "0",
        "--steps-per-eval-image", "0",
        "--steps-per-eval-all-images", "0",
        "--pipeline.datamanager.max-thread-workers", str(IMAGE_CACHE_WORKERS),
        *args,
    ], check=True, env=env)


def run_training_phase1(dataset_dir: str, train_output_dir: str, iterations=FAST_ITERS) -> None:
    print("\n--- Step 2A: Train Phase 1 ---")
    os.makedirs(train_output_dir, exist_ok=True)

    _train("splatfacto", iterations, [
        "--output-dir", train_output_dir,
        "--pipeline.model.background-color",
        "black",
        "--pipeline.model.camera-optimizer.mode",
        "off",
        "--pipeline.model.refine-every",
        "100",
        "--pipeline.model.stop-split-at",
        "800",
        "--pipeline.model.densify-grad-thresh",
        "0.006",
        "--pipeline.model.cull-alpha-thresh",
        "0.8",
        "nerfstudio-data",
        "--data",
        dataset_dir,
        "--orientation-method",
        "none",
        "--center-method",
        "none",
        "--auto-scale-poses",
        "False",
    ])


def _precompute_mesh_curvature(mesh_path: str, n_samples: int = 200_000):
    mesh = trimesh.load(mesh_path, force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    vc = compute_vertex_curvature(mesh)
    vtree = cKDTree(mesh.vertices.astype(np.float32))
    _, vidx = vtree.query(pts.astype(np.float32), k=1, workers=-1)
    curv = vc[vidx]
    return pts.astype(np.float32), curv.astype(np.float32)


def _load_sparse_pc_points(dataset_dir: str, filename: str = SPARSE_PC_FILENAME) -> np.ndarray:
    pc_path = os.path.join(dataset_dir, filename)
    if not os.path.exists(pc_path):
        raise FileNotFoundError(f"Sparse point cloud not found: {pc_path}")

    ply = PlyData.read(pc_path)
    v = ply["vertex"].data
    pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise RuntimeError(f"Invalid sparse point cloud contents in {pc_path}")
    return pts


def _load_ply_positions(ply_path: str) -> np.ndarray:
    if not os.path.exists(ply_path):
        raise FileNotFoundError(f"PLY not found: {ply_path}")

    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise RuntimeError(f"Invalid PLY contents in {ply_path}")
    return pts


@torch.no_grad()
def _restrict_target_dict_to_phase1_exported(
    target_dict,
    keys,
    phase1_ply_path: str,
    warn_thresh: float = PHASE1_MATCH_WARN_THRESH,
):
    """
    Restrict the checkpoint tensors in target_dict to the Gaussians that were
    actually exported in Phase 1. Matching is done with nearest-neighbor search
    from exported PLY positions to checkpoint means.
    """
    exported_pts = _load_ply_positions(phase1_ply_path)
    ckpt_means_t = target_dict[keys["gauss_params.means"]]
    ckpt_means = ckpt_means_t.detach().cpu().numpy().astype(np.float32)

    if len(exported_pts) > len(ckpt_means):
        raise RuntimeError(
            f"Phase 1 exported PLY has more points than the checkpoint: "
            f"exported={len(exported_pts)}, checkpoint={len(ckpt_means)}"
        )

    tree = cKDTree(ckpt_means)
    dists, nn_idx = tree.query(exported_pts, k=1, workers=-1)
    keep_np = np.unique(nn_idx.astype(np.int64))

    if len(keep_np) == 0:
        raise RuntimeError(
            f"Failed to match any exported Phase 1 points back to the checkpoint: {phase1_ply_path}"
        )

    max_dist = float(np.max(dists)) if len(dists) > 0 else 0.0
    mean_dist = float(np.mean(dists)) if len(dists) > 0 else 0.0
    if max_dist > warn_thresh:
        print(
            f"[WARN] Phase 1 exported-to-checkpoint matching max distance is {max_dist:.6e} "
            f"(mean={mean_dist:.6e}). Please verify the exporter keeps centers unchanged."
        )

    if len(keep_np) != len(exported_pts):
        print(
            f"[WARN] Exported PLY vertex count ({len(exported_pts)}) and unique matched checkpoint count "
            f"({len(keep_np)}) differ. Duplicate nearest matches may exist."
        )

    keep = torch.from_numpy(keep_np).long().to(device=ckpt_means_t.device)
    for suf, full_key in keys.items():
        target_dict[full_key] = target_dict[full_key][keep].contiguous()

    return {
        "n_exported_ply": int(len(exported_pts)),
        "n_matched_ckpt": int(len(keep_np)),
        "match_max_dist": max_dist,
        "match_mean_dist": mean_dist,
    }


def _greedy_select_spread_points(candidates: np.ndarray, scores: np.ndarray, count: int, min_separation: float) -> np.ndarray:
    """
    Greedy farthest/high-score subset selection.
    Returns indices into `candidates`.
    """
    if len(candidates) == 0 or count <= 0:
        return np.zeros((0,), dtype=np.int64)

    order = np.argsort(scores)[::-1]
    selected = []

    for idx in order:
        p = candidates[idx]
        keep = True
        if selected:
            sel_pts = candidates[np.asarray(selected, dtype=np.int64)]
            if np.min(np.linalg.norm(sel_pts - p[None, :], axis=1)) < min_separation:
                keep = False
        if keep:
            selected.append(int(idx))
            if len(selected) == count:
                break

    if len(selected) < count:
        used = set(selected)
        for idx in order:
            if int(idx) in used:
                continue
            selected.append(int(idx))
            if len(selected) == count:
                break

    return np.asarray(selected, dtype=np.int64)


@torch.no_grad()
def expand_to_k_by_sparse_pc_holes(
    target_dict,
    keys,
    k: int,
    dataset_dir: str,
    coverage_factor: float = SPARSE_PC_COVERAGE_FACTOR,
    small_ball_factor: float = SPARSE_PC_SMALL_BALL_FACTOR,
    min_radius: float = SPARSE_PC_MIN_RADIUS,
    min_separation_factor: float = SPARSE_PC_MIN_SEPARATION_FACTOR,
    new_opacity: float = NEW_POINT_OPACITY,
) -> None:
    """
    Fill the N < K deficit using uncovered points from sparse_pc.ply.

    New centers:
      - choose sparse surface samples that are far from existing GS centers
      - prefer uncovered points first
      - use greedy spacing so new points spread across holes

    New parameters:
      - center: selected sparse point
      - scale: small isotropic ball
      - quat/features: copied from nearest existing GS for a stable initialization
      - opacity: low initial opacity
    """
    means = target_dict[keys["gauss_params.means"]]
    scales = target_dict[keys["gauss_params.scales"]]
    quats = target_dict[keys["gauss_params.quats"]]
    features_dc = target_dict[keys["gauss_params.features_dc"]]
    features_rest = target_dict[keys["gauss_params.features_rest"]]
    opacities = target_dict[keys["gauss_params.opacities"]]

    device = means.device
    dtype = means.dtype

    N = int(means.shape[0])
    if N >= k:
        return

    deficit = int(k - N)
    print(f"[Gaussian completion] N ({N}) is less than target K ({k}). Filling {deficit} holes from sparse_pc.ply ...")

    sparse_pts = _load_sparse_pc_points(dataset_dir)
    means_np = means.detach().cpu().numpy().astype(np.float32)
    scales_lin_np = np.exp(scales.detach().cpu().numpy().astype(np.float32))

    max_axis_radius = scales_lin_np.max(axis=1)
    median_radius = float(np.median(max_axis_radius)) if len(max_axis_radius) > 0 else min_radius
    coverage_radius = max(coverage_factor * median_radius, min_radius)
    new_radius = max(small_ball_factor * median_radius, min_radius)
    min_separation = max(min_separation_factor * new_radius, min_radius)

    tree_existing = cKDTree(means_np)
    dists, nearest_idx = tree_existing.query(sparse_pts, k=1, workers=-1)

    uncovered_mask = dists > coverage_radius
    uncovered_pts = sparse_pts[uncovered_mask]
    uncovered_dists = dists[uncovered_mask]
    uncovered_parent_idx = nearest_idx[uncovered_mask]

    print(
        f"[Gaussian completion] sparse_pc points={len(sparse_pts)}, uncovered={int(uncovered_mask.sum())}, "
        f"coverage_radius={coverage_radius:.6f}, new_radius={new_radius:.6f}"
    )

    if len(uncovered_pts) > 0:
        chosen_local_idx = _greedy_select_spread_points(
            candidates=uncovered_pts,
            scores=uncovered_dists,
            count=min(deficit, len(uncovered_pts)),
            min_separation=min_separation,
        )
        chosen_pts = uncovered_pts[chosen_local_idx]
        chosen_parent = uncovered_parent_idx[chosen_local_idx]
    else:
        chosen_pts = np.zeros((0, 3), dtype=np.float32)
        chosen_parent = np.zeros((0,), dtype=np.int64)

    if len(chosen_pts) < deficit:
        remaining = deficit - len(chosen_pts)
        print(f"[Gaussian completion] Need {remaining} additional points; using farthest sparse_pc points as backup.")
        backup_idx = _greedy_select_spread_points(
            candidates=sparse_pts,
            scores=dists,
            count=remaining,
            min_separation=min_separation,
        )
        backup_pts = sparse_pts[backup_idx]
        backup_parent = nearest_idx[backup_idx]

        if len(chosen_pts) == 0:
            chosen_pts = backup_pts
            chosen_parent = backup_parent
        else:
            chosen_pts = np.concatenate([chosen_pts, backup_pts], axis=0)
            chosen_parent = np.concatenate([chosen_parent, backup_parent], axis=0)

    if len(chosen_pts) != deficit:
        raise RuntimeError(f"Sparse point sampling selected {len(chosen_pts)} points, expected {deficit}.")

    parent_idx = torch.from_numpy(np.asarray(chosen_parent, dtype=np.int64)).to(device=device)

    new_means = torch.from_numpy(chosen_pts).to(device=device, dtype=dtype)
    new_quats = quats[parent_idx].clone()
    new_features_dc = features_dc[parent_idx].clone()
    new_features_rest = features_rest[parent_idx].clone()

    new_scale_log = float(np.log(new_radius))
    new_scales = torch.full((deficit, 3), new_scale_log, device=device, dtype=scales.dtype)

    new_opacity_logit = float(torch.logit(torch.tensor(new_opacity)).item())
    new_opacities = torch.full(
        (deficit, opacities.shape[1]),
        fill_value=new_opacity_logit,
        device=device,
        dtype=opacities.dtype,
    )

    target_dict[keys["gauss_params.means"]] = torch.cat([means, new_means], dim=0).contiguous()
    target_dict[keys["gauss_params.scales"]] = torch.cat([scales, new_scales], dim=0).contiguous()
    target_dict[keys["gauss_params.quats"]] = torch.cat([quats, new_quats], dim=0).contiguous()
    target_dict[keys["gauss_params.features_dc"]] = torch.cat([features_dc, new_features_dc], dim=0).contiguous()
    target_dict[keys["gauss_params.features_rest"]] = torch.cat([features_rest, new_features_rest], dim=0).contiguous()
    target_dict[keys["gauss_params.opacities"]] = torch.cat([opacities, new_opacities], dim=0).contiguous()

    print(f"[Gaussian completion] Successfully expanded from {N} to {k} splats using sparse_pc hole filling.")


def prune_checkpoint_to_k(
    ckpt_path: str,
    out_ckpt_path: str,
    k: int,
    mesh_path: str,
    dataset_dir: str,
    phase1_ply_path: str,
):
    print("\n--- Step 2B: Distance-aware + Tiny-GS Prefilter + Dampened Curvature Pruning + Pre-Flatten ---")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    target_dict = ckpt["pipeline"]
    keys = {
        f"gauss_params.{name}": f"_model.gauss_params.{name}"
        for name in ("means", "scales", "quats", "features_dc", "features_rest", "opacities")
    }

    N_ckpt_loaded = int(target_dict[keys["gauss_params.means"]].shape[0])
    match_info = _restrict_target_dict_to_phase1_exported(
        target_dict=target_dict,
        keys=keys,
        phase1_ply_path=phase1_ply_path,
    )

    means_t = target_dict[keys["gauss_params.means"]]
    scales_t = target_dict[keys["gauss_params.scales"]]
    opacities_t = target_dict[keys["gauss_params.opacities"]]
    N = int(means_t.shape[0])

    print("=" * 65)
    print(f"[STAT] LOADED CHECKPOINT HAS: {N_ckpt_loaded} GAUSSIANS")
    print(f"[STAT] PHASE 1 EXPORTED PLY HAS: {match_info['n_exported_ply']} GAUSSIANS")
    print(f"[STAT] CHECKPOINT GAUSSIANS USED FOR PRUNE: {N} GAUSSIANS")
    print(
        f"[STAT] EXPORT-TO-CHECKPOINT MATCH DIST: max={match_info['match_max_dist']:.6e}, "
        f"mean={match_info['match_mean_dist']:.6e}"
    )
    print("=" * 65)

    if N > k:
        print("[Prune] Computing surface distance + tiny-GS candidates + dampened curvature scores ...")
        mesh_pts, mesh_curv = _precompute_mesh_curvature(mesh_path)
        tree = cKDTree(mesh_pts)
        means_np = means_t.detach().cpu().numpy().astype(np.float32)
        nn_dist, nn_idx = tree.query(means_np, k=1, workers=-1)

        dist_to_surface = torch.from_numpy(nn_dist.astype(np.float32))
        curv_score = torch.from_numpy(mesh_curv[nn_idx].astype(np.float32))
        c_max = curv_score.max().clamp(min=1e-6)
        curv_norm = (curv_score / c_max).clamp(0.0, 1.0)

        s3 = torch.exp(scales_t)
        s_sorted, _ = s3.sort(dim=1, descending=True)
        s_max = s_sorted[:, 0]
        proj_area = s_sorted[:, 0] * s_sorted[:, 1]

        removable_budget = max(0, N - k)
        survivor_mask = torch.ones(N, dtype=torch.bool)

        dist_median = dist_to_surface.median()
        dist_mad = (dist_to_surface - dist_median).abs().median()
        robust_sigma = torch.clamp(1.4826 * dist_mad, min=1e-6)
        dist_thresh = torch.maximum(
            dist_median + PRUNE_DIST_SIGMA * robust_sigma,
            torch.tensor(PRUNE_DIST_MIN_THRESH, dtype=dist_to_surface.dtype),
        )

        far_mask = dist_to_surface > dist_thresh
        far_idx = torch.nonzero(far_mask, as_tuple=False).squeeze(1)
        if far_idx.numel() > 0 and removable_budget > 0:
            far_order = torch.argsort(dist_to_surface[far_idx], descending=True)
            remove_far = far_idx[far_order[: min(removable_budget, far_idx.numel())]]
        else:
            remove_far = torch.empty(0, dtype=torch.long)

        survivor_mask[remove_far] = False
        budget_left = removable_budget - int(remove_far.numel())

        print(
            f"[Prune] Surface-distance prefilter removed {int(remove_far.numel())} / {N} "
            f"splats with threshold {dist_thresh.item():.6f}."
        )

        tiny_mask = survivor_mask & (s_max < PRUNE_TINY_LONGEST_THRESH)
        tiny_idx = torch.nonzero(tiny_mask, as_tuple=False).squeeze(1)
        if tiny_idx.numel() > 0 and budget_left > 0:
            tiny_order = torch.argsort(s_max[tiny_idx], descending=False)
            remove_tiny = tiny_idx[tiny_order[: min(budget_left, tiny_idx.numel())]]
        else:
            remove_tiny = torch.empty(0, dtype=torch.long)

        survivor_mask[remove_tiny] = False

        print(
            f"[Prune] Tiny-GS prefilter removed {int(remove_tiny.numel())} / {N} "
            f"splats with longest-axis threshold {PRUNE_TINY_LONGEST_THRESH:.6f}."
        )

        survivors = int(survivor_mask.sum().item())
        print(f"[Prune] Survivors after prefilters: {survivors} (target keep = {k})")

        # Stage 2: Dampened Curvature-Aware Filtering
        op = torch.sigmoid(opacities_t).squeeze(-1)

        lambda_curv = 0.2
        score = op * proj_area * (1.0 + lambda_curv * curv_norm)

        score = torch.where(op > 0.05, score, torch.zeros_like(score))
        score = score.masked_fill(~survivor_mask, -1e30)

        keep = torch.topk(score, k=k, largest=True, sorted=False).indices
        keep = torch.sort(keep).values

        n_high = int((curv_norm[keep] > 0.5).sum())
        n_tiny_survivors = int((s_max[keep] < PRUNE_TINY_LONGEST_THRESH).sum().item())
        print(
            f"[Prune] {N} -> {k} splats after dampened pruning (lambda={lambda_curv}). "
            f"High-curvature: {n_high}/{k} ({100 * n_high / k:.1f}%), "
            f"tiny-longest survivors: {n_tiny_survivors}/{k}"
        )

        for suf, full_key in keys.items():
            target_dict[full_key] = target_dict[full_key][keep].contiguous()

    # Sparse point completion for N < K
    elif N < k:
        expand_to_k_by_sparse_pc_holes(
            target_dict=target_dict,
            keys=keys,
            k=int(k),
            dataset_dir=dataset_dir,
        )

    else:
        print(f"[Prune] N matches K exactly ({N}). No pruning or cloning required.")

    # Pre-flatten: clamp smallest-scale axis to log(DISC_THICKNESS)

    scales_kept = target_dict[keys["gauss_params.scales"]]
    s_vals = torch.exp(scales_kept)
    min_idx = s_vals.argmin(dim=1)
    log_thick = float(np.log(DISC_THICKNESS))
    for i in range(scales_kept.shape[0]):
        if scales_kept[i, min_idx[i]].item() > log_thick:
            scales_kept[i, min_idx[i]] = log_thick
    target_dict[keys["gauss_params.scales"]] = scales_kept
    print(f"[Pre-flatten] Normal axis clamped to {log_thick:.4f} for all kept splats.")

    min_logit = float(torch.logit(torch.tensor(0.5)).item())
    target_dict[keys["gauss_params.opacities"]] = torch.maximum(
        target_dict[keys["gauss_params.opacities"]],
        torch.full_like(target_dict[keys["gauss_params.opacities"]], min_logit),
    )

    ckpt["optimizers"] = {}
    ckpt["schedulers"] = {}
    ckpt["scalers"] = {}
    ckpt["step"] = 0

    N_pruned_ckpt = int(target_dict[keys["gauss_params.means"]].shape[0])
    print(f"[STAT] PRUNED CHECKPOINT STORES: {N_pruned_ckpt} GAUSSIANS")

    torch.save(ckpt, out_ckpt_path)
    print(f"[Prune] Saved pruned checkpoint: {out_ckpt_path}")
    print(f"        Size: {os.path.getsize(out_ckpt_path) / 1e6:.1f} MB")


def run_training_phase2(dataset_dir, train_output_dir, pruned_ckpt_path, target_gs, mesh_path, iterations=FAST_ITERS):
    print("\n--- Step 2C: Phase 2 Training (Adaptive Fixed-count SuGaR) ---")

    if not os.path.isfile(pruned_ckpt_path):
        raise FileNotFoundError(pruned_ckpt_path)

    os.makedirs(train_output_dir, exist_ok=True)

    _train("splatfacto-sugar", iterations, [
        "--load-checkpoint", pruned_ckpt_path,
        "--output-dir", train_output_dir,
        "--pipeline.model.background-color", "black",
        "--pipeline.model.camera-optimizer.mode", "off",
        "--pipeline.model.disable-strategy", "True",
        "--pipeline.model.prune-to-k", str(target_gs),
        "--pipeline.model.prune-state-dict", "True",
        "--pipeline.model.export-min-opacity", "0.02",
        "--pipeline.model.stop-split-at", "0",
        "--pipeline.model.refine-every", "999999",
        "--pipeline.model.densify-grad-thresh", "999",
        "--pipeline.model.cull-alpha-thresh", "0.0",
        "--pipeline.model.reset-alpha-every", "999999",
        "--optimizers.opacities.optimizer.lr", "0.0",
        "--pipeline.model.use-sugar", "True",
        "--pipeline.model.mesh-path", mesh_path,
        "--pipeline.model.sugar-start-step", "0",
        "--pipeline.model.sugar-every", "10",
        "--pipeline.model.sugar-surface-weight", "4000.0",
        "--pipeline.model.sugar-normal-weight", "400.0",
        "--pipeline.model.sugar-pull-normal-only", "False",
        "--pipeline.model.sugar-thickness", str(DISC_THICKNESS),
        "--pipeline.model.sugar-thickness-weight", "0.3",
        "--pipeline.model.sugar-min-opacity", "0.02",
        "--pipeline.model.sugar-k-search", "512",
        "nerfstudio-data",
        "--data", dataset_dir,
        "--orientation-method", "none",
        "--center-method", "none",
        "--auto-scale-poses", "False",
    ])


def export_model(train_output_dir: str, nickname: Optional[str] = None):
    print("\n--- Step 3: Exporting Model ---")
    tag = nickname if nickname else "final"
    out_dir = os.path.join(train_output_dir, tag)
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    method = "splatfacto" if nickname == PHASE1_EXPORT_SUBDIR else "splatfacto-sugar"
    configs = list(Path(train_output_dir).glob(f"**/{method}/*/config.yml"))
    if len(configs) != 1:
        raise RuntimeError(f"Expected one {method} configuration in {train_output_dir}, found {len(configs)}")
    config = configs[0]

    sys.path.insert(0, str(NERFSTUDIO))
    try:
        from nerfstudio.exporter.checkpoint_gaussian_export import export_checkpoint
    finally:
        sys.path.pop(0)

    final_ply_path = os.path.join(out_dir, "splat.ply")
    checkpoint = export_checkpoint(config, final_ply_path)
    shutil.copy2(config, os.path.join(out_dir, "config_used.yml"))
    print(f"[DONE] Export complete: {final_ply_path}")
    return final_ply_path, checkpoint


def append_normals_to_ply(ply_path: str, mesh_path: str) -> None:
    print("\n--- Step 4: Appending Explicit Normals to Final PLY (Nearest-Face Outward Alignment) ---")

    plydata = PlyData.read(ply_path)
    v_data = plydata['vertex'].data

    positions = np.stack([v_data['x'], v_data['y'], v_data['z']], axis=-1)
    scales = np.stack([v_data['scale_0'], v_data['scale_1'], v_data['scale_2']], axis=-1)
    rots = np.stack([v_data['rot_0'], v_data['rot_1'], v_data['rot_2'], v_data['rot_3']], axis=-1)

    N = len(positions)
    print(f"[INFO] Computing shortest-axis normals for {N} points...")

    q = rots / np.linalg.norm(rots, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = np.zeros((N, 3, 3), dtype=np.float32)
    R[:, 0, 0] = 1 - 2 * (y**2 + z**2)
    R[:, 0, 1] = 2 * (x*y - w*z)
    R[:, 0, 2] = 2 * (x*z + w*y)
    R[:, 1, 0] = 2 * (x*y + w*z)
    R[:, 1, 1] = 1 - 2 * (x**2 + z**2)
    R[:, 1, 2] = 2 * (y*z - w*x)
    R[:, 2, 0] = 2 * (x*z - w*y)
    R[:, 2, 1] = 2 * (y*z + w*x)
    R[:, 2, 2] = 1 - 2 * (x**2 + y**2)

    min_indices = np.argmin(scales, axis=1)
    normals = R[np.arange(N), :, min_indices]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(min=1e-12)

    print("[INFO] Aligning shortest-axis normals with the outward face normal of the nearest mesh sample...")
    mesh = trimesh.load(mesh_path, force="mesh")
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()

    rng = np.random.default_rng(0)
    pts, face_indices = trimesh.sample.sample_surface(
        mesh, 500_000, seed=int(rng.integers(0, 2**31 - 1))
    )
    pts = np.asarray(pts, dtype=np.float32)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    sample_outward = np.asarray(mesh.face_normals[face_indices], dtype=np.float32)

    tree = cKDTree(pts)

    _, nn_idx = tree.query(positions, k=1, workers=-1)
    target_outward = sample_outward[nn_idx]
    dot_prods = np.sum(normals * target_outward, axis=1)
    flip_mask = dot_prods < 0
    normals[flip_mask] = -normals[flip_mask]
    agreement = np.sum(normals * target_outward, axis=1)

    print(f"[INFO] Nearest-face outward alignment flipped {flip_mask.sum()}/{N} normals.")
    print(f"[INFO] Mean cos(normal, outward): {agreement.mean():+.4f}")
    print(f"[INFO] Median cos(normal, outward): {np.median(agreement):+.4f}")

    names = list(v_data.dtype.names)
    has_normals = 'nx' in names and 'ny' in names and 'nz' in names

    if has_normals:
        v_data['nx'] = normals[:, 0]
        v_data['ny'] = normals[:, 1]
        v_data['nz'] = normals[:, 2]
        new_v_data = v_data
    else:
        new_dtype = []
        for n in names:
            new_dtype.append((n, v_data[n].dtype.str))
            if n == 'z':
                new_dtype.append(('nx', '<f4'))
                new_dtype.append(('ny', '<f4'))
                new_dtype.append(('nz', '<f4'))

        new_v_data = np.zeros(N, dtype=new_dtype)
        for n in names:
            new_v_data[n] = v_data[n]
        new_v_data['nx'] = normals[:, 0]
        new_v_data['ny'] = normals[:, 1]
        new_v_data['nz'] = normals[:, 2]

    new_element = PlyElement.describe(new_v_data, 'vertex')
    tmp_ply_path = ply_path + ".tmp"
    PlyData([new_element], text=False).write(tmp_ply_path)
    shutil.move(tmp_ply_path, ply_path)
    print(f"[DONE] Successfully baked nx, ny, nz vectors into {ply_path}")


def generate_3dgs(mesh_path, dataset_dir, target_gs, final_output_dir, *,
                  phase1_iters=FAST_ITERS, phase2_iters=FAST_ITERS) -> str:
    set_seed(42, deterministic=True)

    dataset_dir = os.path.join(dataset_dir, f"gs_{str(target_gs)}")
    final_output_dir = os.path.join(final_output_dir, f"gs_{str(target_gs)}")

    generate_synthetic_data(mesh_path, dataset_dir)
    run_training_phase1(dataset_dir, final_output_dir, phase1_iters)
    phase1_ply_path, ckpt = export_model(final_output_dir, nickname=PHASE1_EXPORT_SUBDIR)

    pruned_ckpt = os.path.join(final_output_dir, f"pruned_to_{str(target_gs)}.ckpt")

    print(f"[INFO] Using Phase 1 exported PLY for prune matching: {phase1_ply_path}")

    prune_checkpoint_to_k(
        ckpt,
        pruned_ckpt,
        k=int(target_gs),
        mesh_path=mesh_path,
        dataset_dir=dataset_dir,
        phase1_ply_path=phase1_ply_path,
    )

    run_training_phase2(dataset_dir, final_output_dir, pruned_ckpt, target_gs, mesh_path, phase2_iters)
    final_ply_path, _ = export_model(final_output_dir)
    append_normals_to_ply(final_ply_path, mesh_path)

    return final_ply_path


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path, help="New directory for this object")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--fast", dest="steps", action="store_const", const=FAST_ITERS,
                        help="Use a 3,000-step limit per stage (default)")
    preset.add_argument("--full", dest="steps", action="store_const", const=10000,
                        help="Set the step limit to 10,000 per stage")
    parser.set_defaults(steps=FAST_ITERS)
    parser.add_argument("--phase1-iters", type=int, help="Override the phase 1 step limit")
    parser.add_argument("--phase2-iters", type=int, help="Override the phase 2 step limit")
    args = parser.parse_args(argv)
    if args.phase1_iters is None:
        args.phase1_iters = args.steps
    if args.phase2_iters is None:
        args.phase2_iters = args.steps
    if args.phase1_iters < 1 or args.phase2_iters < 2:
        parser.error("Phase 1 starts at step 0 and phase 2 resumes at step 1. Set limits of at least 1 and 2.")
    if not args.mesh.is_file():
        parser.error("Mesh file not found")
    args.output.mkdir(parents=True, exist_ok=False)
    print(generate_3dgs(str(args.mesh.resolve()), str(args.output.resolve() / "render"),
                        TARGET_GS, str(args.output.resolve() / "model"),
                        phase1_iters=args.phase1_iters, phase2_iters=args.phase2_iters))


if __name__ == "__main__":
    main()
