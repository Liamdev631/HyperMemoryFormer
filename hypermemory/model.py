"""Tiny byte-level transformer whose feed-forward blocks can be swapped for
MemoryFormer-style memory layers (hashed lookup tables), or for the
HyperMemoryFormer grid variants.

Memory layer variants
---------------------
hash        MemoryFormer (Ding et al., NeurIPS 2024). Each table reads a chunk of
            `dims` projected values, takes their signs as a binary code and looks
            up one of 2**dims cells. The cell is weighted by MemoryFormer's score
            so gradients reach the projection. Ported from the official
            memory_module/compute_code_score (torch path).
grid        Cells laid out on a `dims`-dimensional grid with `levels` cells per
            axis. Each projected value becomes a coordinate in [0, levels-1] and
            the nearest cell is read. Neighbouring cells are NOT coupled, so this
            is the control for "does the grid layout alone matter".
grid_blend  Same grid, but the output is the multilinear blend of the 2**dims
            cells around the coordinate, so neighbouring cells share gradients.
            This is the HyperMemoryFormer idea: nearby cells are related.

With dims=8, levels=2 the grid has the same 256 cells as MemoryFormer's table.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryLayer(nn.Module):
    def __init__(self, d_in, d_out, num_tables, mode="hash", dims=8, levels=2):
        super().__init__()
        assert mode in ("hash", "grid", "grid_blend")
        if mode == "hash":
            levels = 2
        if mode == "grid_blend":
            assert levels >= 2
        self.mode, self.dims, self.levels = mode, dims, levels
        self.num_tables = num_tables
        self.cells = levels ** dims
        self.d_out = d_out
        # MemoryFormer's hashing projection (dense, as in the official code).
        self.proj = nn.Linear(d_in, num_tables * dims)
        self.tables = nn.Parameter(0.02 * torch.randn(num_tables * self.cells, d_out))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.register_buffer("strides", levels ** torch.arange(dims), persistent=False)
        self.register_buffer("offsets", torch.arange(num_tables) * self.cells, persistent=False)
        if mode == "grid_blend":
            corners = torch.tensor(
                [[(c >> d) & 1 for d in range(dims)] for c in range(2 ** dims)])
            self.register_buffer("corners", corners, persistent=False)  # (C, D)
            self.register_buffer("corner_rows", (corners * self.strides).sum(-1), persistent=False)
        self.track_usage = False
        self.register_buffer("usage", torch.zeros(num_tables * self.cells), persistent=False)

    def _flat(self, idx):
        # idx: (..., K, D) integer coords -> (..., K) flat row in self.tables
        return (idx * self.strides).sum(-1) + self.offsets

    def forward(self, x):
        shape = x.shape[:-1]
        z = self.proj(x).float().reshape(-1, self.num_tables, self.dims)  # (N, K, D)

        if self.mode == "hash":
            bits = (z >= 0).long()
            rows = self._flat(bits)                                        # (N, K)
            a = z.abs()
            weights = a.sum(-1) / torch.prod(1 + torch.exp(-2 * a), dim=-1)
            nearest = rows
        else:
            u = torch.sigmoid(z) * (self.levels - 1)                       # (N, K, D)
            if self.mode == "grid":
                idx = u.round().long()
                rows = self._flat(idx)
                weights = (1 - (u - idx).abs()).prod(-1)                   # (N, K)
                nearest = rows
            else:
                lo = u.floor().clamp(max=self.levels - 2)
                f = u - lo                                                  # (N, K, D) in [0, 1]
                lo = lo.long()
                c = self.corners                                            # (C, D)
                rows = self._flat(lo).unsqueeze(-1) + self.corner_rows     # (N, K, C)
                fw = torch.where(c.bool(), f.unsqueeze(2), 1 - f.unsqueeze(2))
                weights = fw.prod(-1)                                       # (N, K, C), sums to 1
                nearest = self._flat((u.round().long()))
        if self.track_usage:
            self.usage += torch.bincount(nearest.reshape(-1), minlength=self.usage.numel()).float()

        n = rows.shape[0]
        out = F.embedding_bag(rows.reshape(n, -1), self.tables,
                              per_sample_weights=weights.reshape(n, -1).to(self.tables.dtype),
                              mode="sum")
        return (out + self.bias).reshape(*shape, self.d_out)


class MemoryBlock(nn.Module):
    """Two stacked memory layers with no activation in between, as in MemoryFormer."""

    def __init__(self, d, num_tables, **kw):
        super().__init__()
        self.m1 = MemoryLayer(d, d, num_tables, **kw)
        self.m2 = MemoryLayer(d, d, num_tables, **kw)

    def forward(self, x):
        return self.m2(self.m1(x))


class DenseFFN(nn.Module):
    def __init__(self, d, mult=4):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, mult * d), nn.Linear(mult * d, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, D // self.heads).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn, self.ffn = Attention(d, heads), ffn

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, variant="hash", d=256, layers=6, heads=4, seq=256,
                 num_tables=32, dims=8, levels=2, vocab=256):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(0.02 * torch.randn(seq, d))

        def ffn():
            if variant == "dense":
                return DenseFFN(d)
            return MemoryBlock(d, num_tables, mode=variant, dims=dims, levels=levels)

        self.blocks = nn.ModuleList(Block(d, heads, ffn()) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

    def memory_layers(self):
        return [m for m in self.modules() if isinstance(m, MemoryLayer)]


def usage_stats(model):
    """Fraction of cells ever hit, and normalised entropy of hits, averaged over layers."""
    used, ent = [], []
    for m in model.memory_layers():
        u = m.usage.view(m.num_tables, m.cells)
        p = u / u.sum(-1, keepdim=True).clamp(min=1)
        used.append((u > 0).float().mean().item())
        h = -(p * p.clamp(min=1e-12).log()).sum(-1) / math.log(m.cells)
        ent.append(h.mean().item())
    if not used:
        return None, None
    return sum(used) / len(used), sum(ent) / len(ent)
