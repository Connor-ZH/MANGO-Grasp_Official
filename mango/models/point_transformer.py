import torch
import torch.nn as nn
import torch.nn.functional as F

GAUSSIAN_DIM = 3 + 3 + 6 + 3  # center, scale, rotation, normal


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    dist = -2 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src ** 2, dim=-1, keepdim=True)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    return torch.clamp(dist, min=0.0)


def knn_indices(xyz: torch.Tensor, k: int) -> torch.Tensor:
    dist = square_distance(xyz, xyz)  # (B, N, N)
    N = dist.shape[1]
    eye = torch.eye(N, device=xyz.device).unsqueeze(0)
    dist = dist + eye * 1e6
    return dist.topk(k=k, dim=-1, largest=False)[1]


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    points: (B, N, C)
    idx:    (B, M, K)
    return: (B, M, K, C)
    """
    B, N, C = points.shape
    _, M, K = idx.shape
    idx_base = torch.arange(B, device=points.device).view(B, 1, 1) * N
    idx = (idx + idx_base).reshape(-1)
    points = points.reshape(B * N, C)
    out = points[idx]
    return out.reshape(B, M, K, C)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GaussianTokenStemGeomOnly(nn.Module):
    """
    Input:
        center: (B, N, 3)
        scale:  (B, N, 3)
        rot6d:  (B, N, 6)
        normal: (B, N, 3)
    """
    def __init__(self, embed_dim: int = 128, drop: float = 0.0):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(GAUSSIAN_DIM, embed_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        center: torch.Tensor,
        scale: torch.Tensor,
        rot6d: torch.Tensor,
        normal,
    ) -> torch.Tensor:
        x = torch.cat([center, scale, rot6d, normal], dim=-1)
        return self.net(x)


class RelativeGeometryEncodingGeomOnly(nn.Module):
    """
    Edge features:
        rel_pos   : 3
        rel_dist  : 1
        rel_scale : 3
    total = 7
    """
    def __init__(self, edge_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, edge_dim),
            nn.GELU(),
            nn.Linear(edge_dim, edge_dim),
        )

    def forward(
        self,
        center_i: torch.Tensor,
        center_j: torch.Tensor,
        scale_i: torch.Tensor,
        scale_j: torch.Tensor,
    ) -> torch.Tensor:
        rel_pos = center_j - center_i                       # (B, N, K, 3)
        rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)  # (B, N, K, 1)
        rel_scale = scale_j - scale_i                      # (B, N, K, 3)
        geom = torch.cat([rel_pos, rel_dist, rel_scale], dim=-1)
        return self.net(geom)


class LocalGaussianAttentionGeomOnly(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        edge_dim: int = 32,
        drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale_factor = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.rel_geom = RelativeGeometryEncodingGeomOnly(edge_dim=edge_dim)
        self.edge_to_k = nn.Linear(edge_dim, dim)
        self.edge_to_v = nn.Linear(edge_dim, dim)
        self.edge_to_bias = nn.Linear(edge_dim, num_heads)

        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        x: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
        knn_idx: torch.Tensor,
    ) -> torch.Tensor:
        B, N, C = x.shape
        K = knn_idx.shape[-1]

        x_j = index_points(x, knn_idx)           # (B, N, K, C)
        c_j = index_points(center, knn_idx)      # (B, N, K, 3)
        s_j = index_points(scale, knn_idx)       # (B, N, K, 3)

        c_i = center.unsqueeze(2).expand(-1, -1, K, -1)
        s_i = scale.unsqueeze(2).expand(-1, -1, K, -1)

        edge_feat = self.rel_geom(c_i, c_j, s_i, s_j)

        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).unsqueeze(2)
        k = self.k_proj(x_j).view(B, N, K, self.num_heads, self.head_dim)
        v = self.v_proj(x_j).view(B, N, K, self.num_heads, self.head_dim)

        edge_k = self.edge_to_k(edge_feat).view(B, N, K, self.num_heads, self.head_dim)
        edge_v = self.edge_to_v(edge_feat).view(B, N, K, self.num_heads, self.head_dim)
        edge_bias = self.edge_to_bias(edge_feat)

        attn = ((q * (k + edge_k)).sum(dim=-1) * self.scale_factor) + edge_bias
        attn = F.softmax(attn, dim=2)
        attn = self.drop(attn)

        out = (attn.unsqueeze(-1) * (v + edge_v)).sum(dim=2)
        out = out.reshape(B, N, C)
        out = self.out_proj(out)
        out = self.drop(out)
        return out


class LocalGaussianTransformerBlockGeomOnly(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        edge_dim: int = 32,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LocalGaussianAttentionGeomOnly(
            dim=dim,
            num_heads=num_heads,
            edge_dim=edge_dim,
            drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, int(dim * mlp_ratio), drop=drop)

    def forward(
        self,
        x: torch.Tensor,
        center: torch.Tensor,
        scale: torch.Tensor,
        knn_idx: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), center, scale, knn_idx)
        x = x + self.ffn(self.norm2(x))
        return x


class GlobalRefinementBlock(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=drop,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        out, _ = self.attn(x_norm, x_norm, x_norm, need_weights=False)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


class GaussianObjectEncoder(nn.Module):
    """Encode each Gaussian with local geometry and global self-attention."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_local_blocks: int = 4,
        num_heads: int = 4,
        k: int = 16,
        edge_dim: int = 32,
        mlp_ratio: float = 4.0,
        drop: float = 0.1,
    ):
        super().__init__()
        self.k = k
        self.stem = GaussianTokenStemGeomOnly(embed_dim, drop)
        self.local_blocks = nn.ModuleList([
            LocalGaussianTransformerBlockGeomOnly(
                dim=embed_dim,
                num_heads=num_heads,
                edge_dim=edge_dim,
                mlp_ratio=mlp_ratio,
                drop=drop,
            )
            for _ in range(num_local_blocks)
        ])

        self.global_block = GlobalRefinementBlock(embed_dim, num_heads, mlp_ratio, drop)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        center: torch.Tensor,
        scale: torch.Tensor,
        rot6d: torch.Tensor,
        normal: torch.Tensor,
    ) -> torch.Tensor:
        x = self.stem(center, scale, rot6d, normal)
        knn_idx = knn_indices(center, self.k)

        for blk in self.local_blocks:
            x = blk(x, center, scale, knn_idx)

        return self.out_norm(self.global_block(x))
