from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from mango.paths import ROOT_DIR

from mango.kinematics.hand_model import create_hand_model


from mango.datasets.fields import load_object, evaluation_batch


class GoogleCMapDataset(Dataset):
    """One evaluation batch for each hand and Google Scanned Object."""

    def __init__(
        self,
        batch_size: int,
        robot_names: list = None,
        debug_object_names: list = None,
        use_gaussian: bool = True,
        gaussian_count: int = 256,
        robot_keypoint_num: int = 256,
        mode: str = "test",
    ):
        if mode != "test":
            raise NotImplementedError(
                "GoogleCMapDataset supports test mode only. "
                "There is no grasp metadata / target_q supervision for train or val."
            )

        self.mode = mode
        self.batch_size = batch_size
        self.robot_names = robot_names if robot_names is not None else ["shadowhand", "barrett", "allegro"]
        if not use_gaussian:
            raise ValueError("MultiGripperGrasp requires Gaussian inputs")
        self.gaussian_count = gaussian_count
        self.google_3dgs_root = Path(ROOT_DIR) / "data/3dgs/google_scan"

        self.hands = {}
        for robot_name in self.robot_names:
            self.hands[robot_name] = create_hand_model(
                robot_name,
                torch.device("cpu"),
                num_points=robot_keypoint_num,
            )

        suffix = f"_{gaussian_count}.ply"
        available = {p.name[:-len(suffix)] for p in self.google_3dgs_root.glob(f"*{suffix}")}
        self.object_names = sorted(available) if debug_object_names is None else list(debug_object_names)
        missing = set(self.object_names) - available
        if missing:
            raise FileNotFoundError(f"Missing Gaussian objects: {sorted(missing)}")
        if not self.object_names:
            raise RuntimeError("No Google objects available for the requested settings.")

        self.combination = sorted(
            (robot_name, object_name)
            for robot_name in self.robot_names
            for object_name in self.object_names
        )

    def __getitem__(self, index):
        robot, obj = self.combination[index]
        path = self.google_3dgs_root / f"{obj}_{self.gaussian_count}.ply"
        gs = load_object(path, self.gaussian_count)
        return evaluation_batch(self.hands[robot], robot, obj, gs, self.batch_size)

    def __len__(self):
        return len(self.combination)


def create_dataloader(
    cfg,
    mode,
    use_gaussian=True,
    robot_keypoint_num=256,
    gaussian_count=256,
    robot_names=None,
    debug_object_names=None,
):
    dataset = GoogleCMapDataset(
        batch_size=cfg.batch_size,
        robot_names=cfg.robot_names if robot_names is None else robot_names,
        mode=mode,
        debug_object_names=cfg.debug_object_names if not debug_object_names else debug_object_names,
        use_gaussian=use_gaussian,
        gaussian_count=gaussian_count,
        robot_keypoint_num=robot_keypoint_num,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=cfg.num_workers,
        shuffle=False,
    )
    return dataloader
