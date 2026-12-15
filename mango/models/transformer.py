"""
The code is sourced from https://github.com/r-pad/taxpose, which builds upon
the transformer model from https://github.com/WangYueFt/dcp/blob/master/model.py.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def clones(module, count):
    return nn.ModuleList(copy.deepcopy(module) for _ in range(count))


class Transformer(nn.Module):
    """Update query tokens from context. Each direction has its own weights."""

    def __init__(self, emb_dim):
        super().__init__()
        self.model = EncoderDecoder(emb_dim)

    def forward(self, query, context):
        return self.model(query, context)


class EncoderDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        attention = MultiHeadedAttention(dim, heads=4)
        ff = PositionwiseFeedForward(dim, hidden_dim=1024)
        self.encoder = TransformerStack(dim, EncoderLayer(dim, attention, ff))
        self.decoder = TransformerStack(dim, DecoderLayer(dim, copy.deepcopy(attention), copy.deepcopy(ff)))

    def forward(self, query, context):
        return self.decoder(query, self.encoder(context))


class LayerNorm(nn.Module):
    """Normalize by the sample standard deviation plus epsilon."""

    def __init__(self, dim):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(dim))
        self.b_2 = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + 1e-6) + self.b_2


class TransformerStack(nn.Module):
    def __init__(self, dim, layer):
        super().__init__()
        self.layers = nn.ModuleList([layer])
        self.norm = LayerNorm(dim)

    def forward(self, x, *args):
        for layer in self.layers:
            x = layer(x, *args)
        return self.norm(x)


class EncoderLayer(nn.Module):
    def __init__(self, dim, attention, ff):
        super().__init__()
        self.self_attn = attention
        self.feed_forward = ff
        self.sublayer = clones(SublayerConnection(dim), 2)

    def forward(self, x):
        x = self.sublayer[0](x, self.self_attn)
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    def __init__(self, dim, attention, ff):
        super().__init__()
        self.self_attn = attention
        self.src_attn = copy.deepcopy(attention)
        self.feed_forward = ff
        self.sublayer = clones(SublayerConnection(dim), 3)

    def forward(self, x, memory):
        x = self.sublayer[0](x, self.self_attn)
        x = self.sublayer[1](x, self.src_attn, memory)
        return self.sublayer[2](x, self.feed_forward)


class SublayerConnection(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = LayerNorm(dim)

    def forward(self, x, layer, *args):
        return x + layer(self.norm(x), *args)


class MultiHeadedAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.head_dim = dim // heads
        self.heads = heads
        self.linears = clones(nn.Linear(dim, dim), 4)

    def forward(self, query, memory=None):
        if memory is None:
            memory = query
        batch, count, dim = query.shape
        q, k, v = [
            proj(x).view(batch, -1, self.heads, self.head_dim).transpose(1, 2).contiguous()
            for proj, x in zip(self.linears, (query, memory, memory))
        ]
        scores = torch.matmul(q, k.transpose(-2, -1).contiguous()) / math.sqrt(self.head_dim)
        values = torch.matmul(F.softmax(scores, dim=-1), v)
        return self.linears[3](values.transpose(1, 2).contiguous().view(batch, count, dim))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w_1 = nn.Linear(dim, hidden_dim)
        self.w_2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.w_2(F.relu(self.w_1(x)))
