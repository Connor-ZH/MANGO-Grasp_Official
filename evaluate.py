"""Shared cache, optimization and asynchronous Isaac pipeline for both benchmarks."""
import os
from pathlib import Path

import hydra
import torch
import torch.multiprocessing as mp

from mango.geometry.rotation import gaussian_rotation_matrix
from mango.kinematics.hand_model import create_hand_model
from mango.optimization.grasp_optimization import optimize_grasp_q
from mango.paths import ROOT_DIR
from mango.prediction import predict_field
from mango.utils.seed import set_seed
from mango.datasets import CMapDataset, GoogleCMapDataset
from evaluation.common import ISAAC_BATCH_LIMIT, KEYPOINTS, STEPS, EvaluationRun, split_inputs
from evaluation.isaac.batch_validator import BatchValidator


def load_debug_object_names(list_path: Path):
    if not list_path.is_file():
        raise FileNotFoundError(f"Could not find benchmark object list: {list_path}")

    object_names = []
    with open(list_path, "r") as f:
        for line in f:
            object_name = line.strip()
            if not object_name:
                continue
            object_names.append(object_name)

    if len(object_names) == 0:
        raise ValueError(f"Benchmark object list is empty: {list_path}")

    return object_names


def _load_data(run):
    cfg = run.cfg
    common = dict(
        mode="test",
        robot_keypoint_num=KEYPOINTS,
        use_gaussian=cfg.training.use_gaussian,
        gaussian_count=cfg.training.gaussian_count,
        robot_names=run.robots,
    )
    if run.google:
        path = Path(cfg.get("evaluation", {}).get("object_list", Path(ROOT_DIR) / "splits/multigripper40.txt"))
        names = load_debug_object_names(path)
        print(f"Loaded {len(names)} benchmark objects from {path}")
        loader = GoogleCMapDataset.create_dataloader(cfg.dataset, debug_object_names=names, **common)
        run.start_metadata(loader, object_list=path)
    else:
        loader = CMapDataset.create_dataloader(
            cfg.dataset, use_rho=cfg.training.use_rho, clamp_scale=cfg.training.clamp_scale, **common
        )
        run.start_metadata(loader)
    return loader


@torch.no_grad()
def _predict_split(network, inputs):
    return predict_field(network, *inputs), gaussian_rotation_matrix(inputs[2])


def _cache_predictions(network, dataloader, run):
    cfg, device = run.cfg, run.device
    batch_size = cfg.dataset.batch_size
    inference_records = []
    for data in dataloader:
        robot_name, object_name = data["robot_name"], data["object_name"]
        inference_items = []
        for _, initial_q, inputs in split_inputs(
            data, batch_size, cfg.split_batch_size, device
        ):
            _, gs_center, _, gs_scale, gs_normal = inputs
            pred_dist, gs_rotmats = _predict_split(network, inputs)
            inference_items.append({
                "initial_q": initial_q.detach().cpu(),
                "pred_dist": pred_dist.detach().cpu(),
                "gs_center": gs_center.detach().cpu(),
                "gs_scale": gs_scale.detach().cpu(),
                "gs_rotmats": gs_rotmats.detach().cpu(),
                "gs_normal": gs_normal.detach().cpu(),
            })

        print(f"[{object_name}] Cached inference for {len(inference_items)} split(s).")
        inference_records.append({
            "robot_name": robot_name,
            "object_name": object_name,
            "inference_items": inference_items,
        })

    print(f"Cached inference for {len(inference_records)} object(s). Starting optimization/Isaac pipeline.")
    return inference_records


def _optimize_object(run, hand, record):
    cfg, device = run.cfg, run.device
    robot, obj = record["robot_name"], record["object_name"]
    initial, predicted, centers = [], [], []
    for item in record["inference_items"]:
        initial_q = item["initial_q"].to(device)
        pred_dist = item["pred_dist"].to(device)
        gs_center = item["gs_center"].to(device)
        gs_scale = item["gs_scale"].to(device)
        gs_rotmats = item["gs_rotmats"].to(device)
        gs_normal = item["gs_normal"].to(device)

        result = optimize_grasp_q(
            initial_q=initial_q, pred_dist=pred_dist, gs_center=gs_center, gs_scale=gs_scale,
            gs_rotmats=gs_rotmats, gs_normal=gs_normal, hand=hand, cfg=cfg, device=device,
            steps=STEPS, options=run.options, return_result=True,
        )
        if not torch.isfinite(pred_dist).all() or not torch.isfinite(result.q).all():
            raise ValueError(f"Non-finite prediction or optimized grasp for {robot}/{obj}.")
        if cfg.get("evaluation", {}).get("require_cuda_graph", False) and not result.graph_enabled:
            raise RuntimeError(f"CUDA Graph was not active for {robot}/{obj}.")
        run.record_backend(hand, robot, obj, initial_q, result)
        initial.append(initial_q)
        predicted.append(result.q)
        centers.append(gs_center)
    return torch.cat(initial), torch.cat(predicted), torch.cat(centers)


def evaluate(cfg, dataset):
    if dataset not in ("cmap", "multigripper"):
        raise ValueError("evaluation.dataset must be 'cmap' or 'multigripper'")
    mp.set_sharing_strategy("file_system")
    run = EvaluationRun(cfg, google=dataset == "multigripper")
    report, device = run.report, run.device
    network = run.load_network()
    dataloader = _load_data(run)
    validator = BatchValidator(ISAAC_BATCH_LIMIT, report.work_dir, report.record)
    records = _cache_predictions(network, dataloader, run)
    del network
    if device.type == "cuda":
        torch.cuda.empty_cache()

    current_robot = None
    for record in records:
        robot = record["robot_name"]
        if robot != current_robot:
            if current_robot is not None:
                validator.flush(wait=True)
                report.summarize(current_robot)
            hand = create_hand_model(robot, device, num_points=KEYPOINTS)
            current_robot = robot

        validator.submit(robot, record["object_name"], *_optimize_object(run, hand, record))
        record["inference_items"].clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    validator.flush(wait=True)
    report.summarize(current_robot)
    report.save()


@hydra.main(version_base="1.2", config_path=os.path.join(ROOT_DIR, "configs"), config_name="train")
def main(cfg):
    seed = int(cfg.seed)
    print(f"Validation seed: {seed}")
    set_seed(seed)
    torch.set_num_threads(8)
    evaluate(cfg, cfg.get("evaluation", {}).get("dataset", "cmap"))


if __name__ == "__main__":
    main()
