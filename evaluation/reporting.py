"""Benchmark logs, per-hand statistics and grasp artifacts."""
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
from omegaconf import OmegaConf

from mango.paths import ROOT


COLUMNS = ("robot", "success_rate_pct")


class EvaluationReport:
    def __init__(self, cfg, experiment, *, google):
        self.experiment = experiment
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Running experiment with config: {experiment}")
        output = cfg.get("evaluation", {}).get("output_dir")
        self.isolated = bool(output)
        if output:
            self.directory = Path(output).expanduser().resolve()
            self.directory.mkdir(parents=True, exist_ok=False)
            self.log = self.directory / "validation.log"
            self.csv = self.directory / "results.csv"
            self.grasps = self.directory / "grasps.pt"
            self.work_dir = self.directory / "isaac_tmp"
            OmegaConf.save(cfg, self.directory / "resolved_config.yaml")
        else:
            suffix = "_google" if google else ""
            self.directory = ROOT / "validate_output"
            self.directory.mkdir(parents=True, exist_ok=True)
            self.log = self.directory / f"{experiment}{suffix}_{timestamp}.log"
            self.csv = self.directory / f"{experiment}{suffix}_{timestamp}.csv"
            (ROOT / "vis_info").mkdir(exist_ok=True)
            self.grasps = ROOT / "vis_info" / f"{experiment}_{timestamp}{suffix}.pt"
            self.work_dir = None
        self.records = []
        self._reset_hand()

    def start(self):
        print(f"Result directory: {self.directory}")
        with self.csv.open("x", newline="") as f:
            csv.writer(f).writerow(COLUMNS)

    def _reset_hand(self):
        self.successes = self.total = 0

    def record(self, robot_name, object_name, initial_q, predict_q, object_pc, success, isaac_q, object_pose):
        self.records.append(dict(robot_name=robot_name, object_name=object_name, initial_q=initial_q,
                                 predict_q=predict_q, object_pc=object_pc, success=success,
                                 isaac_q=isaac_q, object_pose=object_pose))
        self.successes += success.sum().item()
        self.total += len(success)

    def summarize(self, robot):
        if robot is None or not self.total:
            return
        rate = 100.0 * self.successes / self.total
        message = f"[{robot}] Success rate: {rate:.2f}%"
        print(message)
        with self.log.open("a") as f:
            print(message, file=f)
        with self.csv.open("a", newline="") as f:
            csv.writer(f).writerow([robot, rate])
        self._reset_hand()

    def save(self):
        self.grasps.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.records, self.grasps)
        if self.isolated:
            with (self.directory / "completed.json").open("x") as f:
                json.dump({"object_hand_batches": len(self.records),
                           "completed_at": datetime.now().isoformat()}, f, indent=2)
