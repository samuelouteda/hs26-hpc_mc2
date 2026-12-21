import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPA_MultiHeadAttention(nn.Module):
    """Multi-head self-attention using PyTorch scaled dot-product attention."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.h = num_heads
        self.dh = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.h, self.dh)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        # SDPA applies the default 1/sqrt(head_dim) scaling.
        # dropout_p=0.0 preserves the original manual implementation.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
        )

        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SDPA_MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Linear(mlp_ratio * dim, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(
        self,
        img_size=256,
        patch=16,
        dim=256,
        depth=4,
        heads=8,
        num_classes=365,
    ):
        super().__init__()
        self.patch = patch
        n_tokens = (img_size // patch) ** 2

        self.patch_embed = nn.Linear(3 * patch * patch, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.blocks = nn.Sequential(
            *[Block(dim, heads) for _ in range(depth)]
        )

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch

        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5)

        return x.reshape(
            B,
            (H // p) * (W // p),
            C * p * p,
        )

    def forward(self, x):
        tokens = self.patch_embed(self.patchify(x)) + self.pos_embed
        tokens = self.blocks(tokens)
        pooled = self.norm(tokens).mean(dim=1)
        return self.head(pooled)