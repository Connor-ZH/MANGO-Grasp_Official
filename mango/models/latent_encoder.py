import torch
import torch.nn as nn
import torch.nn.functional as F


class ResnetBlockFC(nn.Module):
    """Project fused features to the hidden width with a residual branch."""

    def __init__(self, size_in, size_out):
        super().__init__()
        self.fc_0 = nn.Linear(size_in, size_out)
        self.fc_1 = nn.Linear(size_out, size_out)
        self.shortcut = nn.Linear(size_in, size_out, bias=False)
        nn.init.zeros_(self.fc_1.weight)

    def forward(self, x):
        hidden = self.fc_0(F.relu(x))
        residual = self.fc_1(F.relu(hidden))
        return F.leaky_relu(self.shortcut(x) + residual, negative_slope=0.2)


class LatentEncoder(nn.Module):
    def __init__(self, in_dim, dim, out_dim):
        super().__init__()
        self.block = ResnetBlockFC(in_dim, dim)
        self.fc_mu = nn.Linear(dim, out_dim)
        self.fc_logvar = nn.Linear(dim, out_dim)

    def forward(self, x):
        x = self.block(x)
        return self.fc_mu(x), self.fc_logvar(x)


class LateFusionCvaeEncoder(nn.Module):
    def __init__(self, robot_feat_dim, object_feat_dim, latent_dim):
        super().__init__()

        self.target_conv = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 1)
        )

        self.robot_conv = nn.Sequential(
            nn.Conv1d(robot_feat_dim, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 1)
        )

        self.object_conv = nn.Sequential(
            nn.Conv1d(object_feat_dim, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 1)
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(256 * 3, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 2 * latent_dim)
        )

    def forward(self, target_pc, robot_emb, object_emb):
        # Conv1d expects [batch, channels, points].

        t_feat = self.target_conv(target_pc.transpose(1, 2))  # (B, 256, N_R)
        r_feat = self.robot_conv(robot_emb.transpose(1, 2))   # (B, 256, N_R)
        o_feat = self.object_conv(object_emb.transpose(1, 2)) # (B, 256, N_O)

        t_global = torch.max(t_feat, dim=2)[0]  # (B, 256)
        r_global = torch.max(r_feat, dim=2)[0]  # (B, 256)
        o_global = torch.max(o_feat, dim=2)[0]  # (B, 256)

        fused = torch.cat([t_global, r_global, o_global], dim=-1)  # (B, 768)

        return self.fusion_mlp(fused)
