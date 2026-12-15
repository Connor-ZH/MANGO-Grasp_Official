"""
The code is sourced from https://github.com/r-pad/taxpose.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPKernel(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        input_dim = 2 * feature_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, hand, obj):
        """Score every ordered hand/object pair in a block."""
        batch, n, dim = hand.shape
        g = obj.shape[1]
        x = hand.unsqueeze(2).expand(-1, -1, g, -1).reshape(-1, dim)
        y = obj.unsqueeze(1).expand(-1, n, -1, -1).reshape(-1, dim)
        scores = self.mlp(torch.cat((x, y), dim=-1))
        return F.relu(scores).reshape(batch, n, g)
