"""Shared benchmark configuration and input batching."""
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from hydra.core.hydra_config import HydraConfig

from evaluation.reporting import EvaluationReport
from mango.optimization.grasp_optimization import GraspOptimizationOptions
from mango.paths import ROOT
from mango.prediction import load_predictor


KEYPOINTS = 256
STEPS = 150
ISAAC_BATCH_LIMIT = 2000


class EvaluationRun:
    def __init__(self, cfg, *, google=False):
        self.cfg = cfg
        self.google = google
        evaluation = cfg.get("evaluation", {})
        self.options = GraspOptimizationOptions(
            enable_contact_prior=evaluation.get("enable_contact_prior", True),
            hand_points_backend=evaluation.get("hand_points_backend", "torch"),
            enable_cuda_graph=True,
        )
        default = (["sharpa", "allegro", "barrett", "shadowhand"] if google
                   else ["sharpa", "shadowhand", "allegro", "barrett"])
        self.robots = list(evaluation.get("robot_names", default))
        self.device = torch.device("cuda:0")
        cfg.dataset.batch_size = 100
        cfg.dataset.num_workers = 0
        print(f"Device: {self.device}")
        print("Name:", cfg.name)
        self.report = EvaluationReport(cfg, HydraConfig.get().job.config_name, google=google)
        self.checkpoint = str(evaluation.get("checkpoint", ROOT / "checkpoints/mango_grasp.ckpt"))
        if not os.path.isfile(self.checkpoint):
            raise FileNotFoundError(self.checkpoint)
        print(f"Contact prior enabled: {self.options.enable_contact_prior}")
        print(f"Evaluation hands: {self.robots}")
        self.report.start()

    def load_network(self):
        return load_predictor(self.cfg, self.checkpoint, self.device)

    def start_metadata(self, dataloader, *, object_list=None):
        if not self.report.isolated:
            return
        self.metadata = {
            "seed": int(self.cfg.seed),
            "checkpoint": str(Path(self.checkpoint).resolve()),
            "config_name": self.report.experiment,
        }
        if object_list is not None:
            self.metadata.update(dataset="google40", object_list=str(object_list.resolve()))
        self.metadata.update(
            robot_names=self.robots, object_names=list(dataloader.dataset.object_names),
            grasps_per_object=self.cfg.dataset.batch_size, optimization_steps=STEPS,
            optimization_options=asdict(self.options), robot_keypoint_num=KEYPOINTS,
        )
        self.metadata["isaac_max_batch_size"] = ISAAC_BATCH_LIMIT
        self.metadata.update(
            runtime={"python": sys.executable, "python_version": sys.version,
                     "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda},
            active_point_backends={},
        )
        self.metadata["optimization_batches"] = []
        self._write_metadata("x")

    def _write_metadata(self, mode):
        with (self.report.directory / "metadata.json").open(mode) as f:
            json.dump(self.metadata, f, indent=2)

    def record_backend(self, hand, robot, obj, initial_q, result):
        if not self.report.isolated:
            return
        backends = self.metadata["active_point_backends"]
        if robot not in backends:
            info = hand.get_point_backend_debug_info(q_batch=initial_q, backend=self.options.hand_points_backend)
            info["cuda_graph_active"] = result.graph_enabled
            backends[robot] = info
            print(f"Active hand backend [{robot}]: {json.dumps(info)}")
        self.metadata["optimization_batches"].append({
            "robot": robot, "object": obj, "batch_size": len(initial_q),
            "cuda_graph_active": result.graph_enabled,
        })
        self._write_metadata("w")


def split_inputs(data, batch_size, split_size, device):
    """Yield contiguous slices in dataset order, including any smaller final slice."""
    for start in range(0, batch_size, split_size):
        end = min(start + split_size, batch_size)
        initial_q = data["initial_q"][start:end]
        inputs = tuple(data[key][start:end].to(device) for key in (
            "robot_pc", "gaussian_center", "gaussian_rot", "gaussian_scale", "gaussian_normal",
        ))
        yield end, initial_q, inputs
