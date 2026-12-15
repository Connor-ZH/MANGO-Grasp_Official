import json
import os
import torch
from torch.utils.data import Dataset, DataLoader

from mango.paths import ROOT_DIR

from mango.kinematics.hand_model import create_hand_model


def stable_metadata_sort_key(sample):
    target_q, a, b = sample

    q_key = tuple(float(x) for x in target_q.flatten().tolist())
    return (q_key, str(a), str(b))


class PretrainDataset(Dataset):
    def __init__(
        self,
        robot_names: list = None,
        max_dof: int = 32,
        return_weights=True,
        robot_keypoint_num=256,
        split="train",
        split_seed=42,
        split_dir=os.path.join(ROOT_DIR, f'mango/datasets/pretrain_split'),
    ):
        self.robot_names = robot_names if robot_names is not None else ['barrett', 'allegro', 'shadowhand']
        assert split in ["train", "val"], f"split must be 'train' or 'val', got {split}"

        self.robot_len = {}
        self.hands = {}
        self.samples = []
        self.max_q_len = max_dof
        if not return_weights:
            raise ValueError("Pretraining requires contact weights")
        self.split = split
        self.split_seed = split_seed
        self.split_dir = split_dir

        for robot_name in self.robot_names:
            self.hands[robot_name] = create_hand_model(
                robot_name,
                torch.device('cpu'),
                num_points=robot_keypoint_num
            )

            dataset_path = os.path.join(ROOT_DIR, f'data/MultiDex_filtered/{robot_name}/{robot_name}.pt')
            data = torch.load(dataset_path, map_location="cpu", weights_only=True)
            metadata = list(data['metadata'])

            metadata = sorted(metadata, key=stable_metadata_sort_key)

            split_path = os.path.join(
                self.split_dir,
                f"{robot_name}_split_seed{self.split_seed}.json"
            )
            with open(split_path, "r") as f:
                split_info = json.load(f)

            if self.split == "train":
                selected_indices = split_info["train_indices"]
            else:
                selected_indices = split_info["val_indices"]

            selected_samples = [metadata[i] for i in selected_indices]
            self.robot_len[robot_name] = len(selected_samples)

            for sample in selected_samples:
                self.samples.append((robot_name, sample))

        print(f"[PretrainDataset] Loaded split='{self.split}' seed={self.split_seed}")
        for robot_name in self.robot_names:
            print(f"  {robot_name}: {self.robot_len[robot_name]} samples")
        print(f"  total: {len(self.samples)} samples")

    def __getitem__(self, index):
        robot_name, sample = self.samples[index]
        hand = self.hands[robot_name]

        target_q_raw, _, _ = sample
        target_q = target_q_raw.clone()

        initial_q = hand.get_initial_q(target_q, to_rot6d=True)

        robot_pc_1, weights = hand.get_transformed_links_pc(target_q, return_weights=True)
        robot_pc_1 = robot_pc_1[:, :3]

        robot_pc_2 = hand.get_transformed_links_pc(initial_q)[:, :3]

        padded_target_q = torch.zeros(self.max_q_len + 9, dtype=torch.float32)
        padded_initial_q = torch.zeros(self.max_q_len + 9, dtype=torch.float32)

        current_len = target_q.shape[0]
        padded_target_q[:current_len] = target_q
        padded_initial_q[:current_len] = initial_q

        output = {
            'robot_pc_1': robot_pc_1.float(),
            'robot_pc_2': robot_pc_2.float(),
            'robot_name': robot_name,
            'q_1': padded_target_q.float(),
            'q_2': padded_initial_q.float(),
            'q_1_joint': padded_target_q[9:].float(),
            'q_2_joint': padded_initial_q[9:].float()
        }

        output['weights'] = weights.float()

        return output

    def __len__(self):
        return len(self.samples)


def create_dataloader(
    cfg,
    return_weights=True,
    robot_keypoint_num=256,
    split="train",
    split_seed=42,
):
    dataset = PretrainDataset(
        robot_names=cfg.robot_names,
        max_dof=cfg.max_dof,
        return_weights=return_weights,
        robot_keypoint_num=robot_keypoint_num,
        split=split,
        split_seed=split_seed,
        split_dir=os.path.join(ROOT_DIR, f'mango/datasets/pretrain_split'),
    )

    use_persistent = (cfg.num_workers > 0)

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        persistent_workers=use_persistent,
        shuffle=(split == "train"),
    )
    return dataloader
