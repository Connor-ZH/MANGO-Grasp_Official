import os

import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from mango.models.encoder import Encoder
from mango.utils.checkpoints import load_weights


class FKAwareNetwork(nn.Module):
    def __init__(self, encoder, emb_dim=512, max_dof=32, centered_pc=True):
        super().__init__()
        self.encoder = encoder
        self.centered_pc = centered_pc

        joint_dim = 128
        self.joint_encoder = nn.Sequential(
            nn.Linear(max_dof, joint_dim),
            nn.GELU(),
            nn.Linear(joint_dim, joint_dim)
        )

        self.fk_head = nn.Sequential(
            nn.Linear(emb_dim + joint_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 3)
        )

    def forward(self, pc, joint_angles):
        """
        pc: (B, N, 3) - Expects Root-Relative (Wrist at 0,0,0)
        joint_angles: (B, J)
        """
        if self.centered_pc:
            centroid = torch.mean(pc, dim=1, keepdim=True) # (B, 1, 3)
            pc = pc - centroid

        descriptors = self.encoder(pc)
        joints = self.joint_encoder(joint_angles).unsqueeze(1).expand(-1, pc.shape[1], -1)
        positions = self.fk_head(torch.cat((descriptors, joints), dim=-1))
        return descriptors, positions


def load_robot_encoder(config_path, ckpt_path):
    config_path = os.path.abspath(config_path)
    config_dir = os.path.dirname(config_path)
    config_name = os.path.basename(config_path).replace(".yaml", "")

    if GlobalHydra.instance().is_initialized():
        cfg = compose(config_name=config_name)
    else:
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name=config_name)
    model = build_fk_encoder(cfg)
    load_weights(model, ckpt_path, "encoder.")
    return model.encoder


def build_fk_encoder(cfg):
    if cfg.training.FKAwareNetworkType != 1 or cfg.training.robot_encoder_type != 0:
        raise ValueError("Expected the FK-aware DGCNN pretraining configuration")
    return FKAwareNetwork(
        encoder=Encoder(emb_dim=cfg.model.emb_dim),
        emb_dim=cfg.model.emb_dim,
        max_dof=cfg.dataset.max_dof,
        centered_pc=cfg.training.centered_pc,
    )
