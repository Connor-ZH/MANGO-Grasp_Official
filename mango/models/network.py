"""Predict a hand-keypoint by Gaussian distance field."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from mango.paths import ROOT
from .latent_encoder import LateFusionCvaeEncoder, LatentEncoder
from .mlp import MLPKernel
from .point_transformer import GAUSSIAN_DIM, GaussianObjectEncoder
from .robot_encoder import load_robot_encoder
from .transformer import Transformer


class Network(nn.Module):
    def __init__(self, cfg, mode, robot_encoder):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        dim = cfg.emb_dim
        latent = cfg.latent_dim

        self.encoder_robot = robot_encoder
        self.encoder_object = GaussianObjectEncoder(embed_dim=dim)
        self.transformer_robot = Transformer(dim)
        self.transformer_object = Transformer(dim)

        self.point_encoder = LateFusionCvaeEncoder(dim, dim + GAUSSIAN_DIM, latent)
        self.latent_encoder = LatentEncoder(2 * latent, 4 * latent, latent)
        self.kernel = MLPKernel(dim + latent)

    def forward(self, robot_pc, gs_center, gs_rot, gs_scale, gs_normal, *, target_pc=None):
        """Use target keypoints for training and validation, and a prior for inference."""
        geometry = (gs_center, gs_scale, gs_rot, gs_normal)
        hand, obj = self._encode(robot_pc, geometry)
        z, mu, logvar = self._sample_latent(hand, obj, geometry, target_pc)
        dist = self._predict_field(hand, obj, z)
        return {"dist": dist, "mu": mu, "logvar": logvar}

    def _encode(self, robot_pc, geometry):
        if self.cfg.center_pc:
            robot_pc = robot_pc - robot_pc.mean(dim=1, keepdim=True)
        obj = self.encoder_object(*geometry)
        # Preserve training-time BatchNorm updates in the pretrained encoder.
        with torch.no_grad():
            hand = self.encoder_robot(robot_pc)
        return (
            hand + self.transformer_robot(hand, obj),
            obj + self.transformer_object(obj, hand),
        )

    def _sample_latent(self, hand, obj, geometry, target_pc):
        if self.mode == "train":
            if target_pc is None:
                raise ValueError("Training and validation require target_pc")
            context = torch.cat((obj, *geometry), dim=-1)
            latent = self.point_encoder(target_pc, hand, context)
            mu, logvar = self.latent_encoder(latent)
            z = torch.distributions.Normal(mu, torch.exp(0.5 * logvar)).rsample()
            return z, mu, logvar

        z = torch.randn(hand.shape[0], self.cfg.latent_dim).to(hand.device)
        return z, None, None

    def _predict_field(self, hand, obj, z):
        batch, count, _ = hand.shape
        blocks = 4
        if count != obj.shape[1] or count % blocks:
            raise ValueError("Hand and Gaussian counts must match and be divisible by four")
        z = z.unsqueeze(1).expand(-1, count, -1)
        hand = torch.cat((hand, z), dim=-1)
        obj = torch.cat((obj, z), dim=-1)

        # Bound the temporary pair features to 1/16 of the full field.
        recompute = self.training and torch.is_grad_enabled() and self.cfg.get("checkpoint_pairs", False)
        size = count // blocks
        dist = torch.zeros(batch, count, count, device=hand.device, dtype=torch.float32)
        for i in range(0, count, size):
            for j in range(0, count, size):
                a, b = hand[:, i:i + size], obj[:, j:j + size]
                if recompute:
                    block = checkpoint(self.kernel, a, b, use_reentrant=False)
                else:
                    block = self.kernel(a, b)
                dist[:, i:i + size, j:j + size] = block
        return dist


def create_network(cfg, mode):
    """Build the same architecture for training, standalone evaluation and inference."""
    training = cfg.training
    if (not training.use_gaussian or training.use_gaussian_center_only
            or training.gaussian_encoder_type != 1 or not training.use_rho):
        raise ValueError("Expected a Gaussian Point Transformer with Mahalanobis targets")
    config = ROOT / "configs" / f"{cfg.model.pretrain_config_name}.yaml"
    encoder = load_robot_encoder(config, ROOT / "checkpoints" / cfg.model.pretrain)
    return Network(cfg.model, mode, encoder)
