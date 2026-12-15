import json
import math
import random
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from mango.paths import ROOT
from collections import defaultdict
from mango.datasets.fields import load_object, evaluation_batch

from mango.kinematics.hand_model import create_hand_model


def compute_mahalanobis_matrix(robot_pts, gs_pos, gs_scales_log, gs_rot, clamp_scale=False):
    """Project hand-to-center offsets into each Gaussian frame and scale by its radii."""
    gs_scales_linear = torch.exp(gs_scales_log)
    if clamp_scale:
        gs_scales_linear = torch.clamp(gs_scales_linear, min=1e-3)

    c1 = F.normalize(gs_rot[:, :3], dim=-1)
    c3 = F.normalize(torch.cross(c1, gs_rot[:, 3:], dim=-1), dim=-1)
    c2 = F.normalize(torch.cross(c3, c1, dim=-1), dim=-1)
    gs_rotmats = torch.stack([c1, c2, c3], dim=-1)

    delta = robot_pts[:, None, :] - gs_pos[None, :, :]

    delta_local = torch.einsum("pgi,gij->pgj", delta, gs_rotmats)

    scaled = delta_local / (gs_scales_linear[None, :, :] + 1e-8)
    rho2 = torch.sum(scaled ** 2, dim=-1)

    return torch.sqrt(torch.clamp(rho2,  min=1e-12))


class CMapDataset(Dataset):
    """Sample robots uniformly for training and enumerate robot/object pairs for evaluation."""

    def __init__(self, batch_size, robot_names=None, debug_object_names=None,
                 use_gaussian=True, use_rho=True, clamp_scale=True,
                 gaussian_count=256, robot_keypoint_num=256, mode="train"):
        if mode not in ("train", "test"):
            raise ValueError(f"Unknown dataset mode {mode}")
        if not (use_gaussian and use_rho):
            raise ValueError("CMAP requires Gaussian inputs and Mahalanobis targets")
        self.mode = mode
        self.batch_size = batch_size
        self.robot_names = list(robot_names) if robot_names is not None else ["shadowhand", "barrett", "allegro"]
        self.gaussian_count = gaussian_count
        self.clamp_scale = clamp_scale
        self.hands = {name: create_hand_model(name, torch.device("cpu"), num_points=robot_keypoint_num)
                      for name in self.robot_names}
        folder = ROOT / "data/CMapDataset_filtered"
        split = json.loads((folder / "split_train_validate_objects.json").read_text())
        if set(split["train"]).intersection(split["validate"]):
            raise ValueError("CMAP training and test objects must be disjoint")
        self.object_names = split["train" if mode == "train" else "validate"]
        if debug_object_names is not None:
            if mode == "train" and not set(debug_object_names).issubset(self.object_names):
                raise ValueError("Training objects must belong to the CMAP training split")
            self.object_names = debug_object_names
        self.combination = [(r, o) for r in self.robot_names for o in self.object_names]
        if mode == "test":
            return

        rows = torch.load(folder / "cmap_dataset.pt", map_location="cpu", weights_only=True)["metadata"]
        self.metadata = [(q, o, r) for q, o, r in rows if o in self.object_names and r in self.hands]
        self.by_robot = {r: [] for r in self.robot_names}
        for q, obj, robot in self.metadata:
            self.by_robot[robot].append((q, obj))

    def __len__(self):
        if self.mode == "train":
            return math.ceil(len(self.metadata) / self.batch_size)
        return len(self.combination)

    def _geometry(self, obj):
        path = ROOT / "data/3dgs" / f"{obj}_{self.gaussian_count}.ply"
        return load_object(path, self.gaussian_count)

    def __getitem__(self, index):
        if self.mode == "test":
            robot, obj = self.combination[index]
            return evaluation_batch(self.hands[robot], robot, obj, self._geometry(obj), self.batch_size)

        batch = defaultdict(list)
        objects = {}
        for _ in range(self.batch_size):
            robot = random.choice(self.robot_names)
            q, obj = random.choice(self.by_robot[robot])
            hand = self.hands[robot]
            target, weights = hand.get_transformed_links_pc(q, return_weights=True)
            target = target[:, :3]
            initial = hand.get_initial_q(q)
            if obj not in objects:
                objects[obj] = self._geometry(obj)
            gs = objects[obj]
            batch["robot_name"].append(robot)
            batch["object_name"].append(obj)
            batch["target_q"].append(q)
            batch["robot_pc_initial"].append(hand.get_transformed_links_pc(initial)[:, :3])
            batch["robot_pc_target"].append(target)
            batch["weights"].append(weights)
            batch["rho_gt"].append(compute_mahalanobis_matrix(
                target, gs["pos"], gs["scales"], gs["rot"], clamp_scale=self.clamp_scale))
            for name, key in (("center", "pos"), ("scale", "scales"), ("rot", "rot"), ("normal", "normal")):
                batch["gaussian_" + name].append(gs[key])
        # Different hands can have different joint counts.
        return {k: v if k in ("robot_name", "object_name", "target_q") else torch.stack(v)
                for k, v in batch.items()}


def create_dataloader(cfg, mode, use_gaussian=True, use_rho=True, robot_keypoint_num=256,
                      gaussian_count=256, clamp_scale=True, robot_names=None, debug_object_names=None):
    dataset = CMapDataset(
        batch_size=cfg.batch_size,
        robot_names=cfg.robot_names if robot_names is None else robot_names,
        mode=mode,
        debug_object_names=cfg.debug_object_names if debug_object_names is None else debug_object_names,
        use_gaussian=use_gaussian, use_rho=use_rho, clamp_scale=clamp_scale,
        gaussian_count=gaussian_count, robot_keypoint_num=robot_keypoint_num,
    )
    return DataLoader(dataset, batch_size=None, num_workers=cfg.num_workers, shuffle=mode == "train")
