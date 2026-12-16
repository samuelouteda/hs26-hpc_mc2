import math
import torch
import torch.nn as nn


class ManualMultiHeadAttention(nn.Module):
    """Multi-head self-attention from basic tensor ops (no SDPA, no nn.MultiheadAttention)."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.h = num_heads
        self.dh = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)   # Q, K, V projections fused in one matmul
        self.proj = nn.Linear(dim, dim)      # output projection

    def forward(self, x):                    # x: (B, N, D)
        B, N, D = x.shape
        qkv = self.qkv(x)                                    # (B, N, 3D)
        qkv = qkv.reshape(B, N, 3, self.h, self.dh)          # (B, N, 3, h, dh)
        qkv = qkv.permute(2, 0, 3, 1, 4)                     # (3, B, h, N, dh)
        q, k, v = qkv[0], qkv[1], qkv[2]                     # each (B, h, N, dh)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)  # (B, h, N, N)
        weights = scores.softmax(dim=-1)                       # over key tokens
        out = weights @ v                                      # (B, h, N, dh)

        out = out.transpose(1, 2).reshape(B, N, D)             # merge heads: (B, N, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ManualMultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # residual around attention
        x = x + self.mlp(self.norm2(x))    # residual around MLP
        return x


class ViT(nn.Module):
    def __init__(self, img_size=256, patch=16, dim=256, depth=4, heads=8, num_classes=365):
        super().__init__()
        self.patch = patch
        n_tokens = (img_size // patch) ** 2
        self.patch_embed = nn.Linear(3 * patch * patch, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def patchify(self, x):                                   # (B, 3, H, W)
        B, C, H, W = x.shape
        p = self.patch
        x = x.reshape(B, C, H // p, p, W // p, p)            # (B, C, H/p, p, W/p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)                      # (B, H/p, W/p, C, p, p)
        return x.reshape(B, (H // p) * (W // p), C * p * p)  # (B, N, 3*p*p)

    def forward(self, x):
        tokens = self.patch_embed(self.patchify(x)) + self.pos_embed  # (B, N, D)
        tokens = self.blocks(tokens)
        pooled = self.norm(tokens).mean(dim=1)                        # (B, D)
        return self.head(pooled)                                      # (B, 365)