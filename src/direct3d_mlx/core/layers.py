"""Layers shared by the denoiser and the SDF decoder. Ports of upstream's `LayerNorm`,
`RMSNorm` (`sparse_dit.py`), `MLP`, `Attention` and `CrossAttention` (`sparse_atten.py`).

Depends on: numpy, mlx, and the sibling core modules `rope` and `windows`.
Attribute names equal the torch module names, so a torch `state_dict` loads with no renaming
(MLX lists flatten to `name.0`, `name.1` like `nn.Sequential`).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from direct3d_mlx.core.rope import apply_rope, rope_tables
from direct3d_mlx.core.windows import WindowPartition, window_partition, windowed_attention

EPS = 1e-6


@dataclass(frozen=True, slots=True)
class TokenLayout:
    """Everything attention needs that depends only on token coords; built once per stage.

    Every self-attention layer in a stage (17 blocks and 2 decoder blocks) shares one RoPE table
    and one pair of window partitions: half the heads attend in `windows[0]`, half in
    `windows[1]` (shifted).
    """

    cos: mx.array
    sin: mx.array
    windows: tuple[WindowPartition, WindowPartition]


def token_layout(
    coords: np.ndarray, *, head_dim: int, window_size: int, shift_window: int
) -> TokenLayout:
    """Build the layout for coords `[N, 4]` (batch, then three spatial patch indices)."""
    cos, sin = rope_tables(mx.array(np.asarray(coords)[:, 1:].astype(np.int32)), head_dim)
    return TokenLayout(
        cos=cos,
        sin=sin,
        windows=(
            window_partition(coords, window_size, 0),
            window_partition(coords, window_size, shift_window),
        ),
    )


class LayerNorm(nn.Module):
    """LayerNorm computed in float32 and cast back, like upstream's."""

    def __init__(self, dims: int, *, affine: bool) -> None:
        super().__init__()
        if affine:
            self.weight = mx.ones((dims,))
            self.bias = mx.zeros((dims,))
        self.affine = affine

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32) if self.affine else None
        b = self.bias.astype(mx.float32) if self.affine else None
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, EPS).astype(x.dtype)


class RMSNorm(nn.Module):
    """RMSNorm with a weight, computed in float32 and cast back, like upstream's."""

    def __init__(self, dims: int) -> None:
        super().__init__()
        self.weight = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32)
        return mx.fast.rms_norm(x.astype(mx.float32), w, EPS).astype(x.dtype)


class MLP(nn.Module):
    """`fc2(gelu(fc1(x)))` with a 4x hidden width and exact (erf) GELU."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width, width * 4)
        self.fc2 = nn.Linear(width * 4, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class Attention(nn.Module):
    """Self-attention with 3D RoPE then qk-RMSNorm; half the heads per window partition."""

    def __init__(self, dim: int, num_heads: int, *, qkv_bias: bool, qk_norm: bool) -> None:
        super().__init__()
        if dim % num_heads or num_heads % 2:
            raise ValueError(f"need dim % num_heads == 0 and even heads, got {dim}, {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array, layout: TokenLayout) -> mx.array:
        n = x.shape[0]
        shape = (n, self.num_heads, self.head_dim)
        q = apply_rope(self.to_q(x).reshape(shape), layout.cos, layout.sin)
        k = apply_rope(self.to_k(x).reshape(shape), layout.cos, layout.sin)
        v = self.to_v(x).reshape(shape)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        half = self.num_heads // 2
        regular = windowed_attention(q[:, :half], k[:, :half], v[:, :half], layout.windows[0])
        shifted = windowed_attention(q[:, half:], k[:, half:], v[:, half:], layout.windows[1])
        return self.out_proj(mx.concatenate([regular, shifted], axis=1).reshape(n, -1))


class CrossAttention(nn.Module):
    """Every token attends to all context tokens of the (single) conditioning image."""

    def __init__(
        self, qdim: int, kdim: int, num_heads: int, *, qkv_bias: bool, qk_norm: bool
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = qdim // num_heads
        self.to_q = nn.Linear(qdim, qdim, bias=qkv_bias)
        self.to_k = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.to_v = nn.Linear(kdim, qdim, bias=qkv_bias)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(qdim, qdim)

    def __call__(self, x: mx.array, context: mx.array) -> mx.array:
        """`x` `[N, qdim]`, `context` `[1, S, kdim]` → `[N, qdim]`."""
        if context.shape[0] != 1:
            raise ValueError(f"one conditioning image per call, got batch {context.shape[0]}")
        n, s = x.shape[0], context.shape[1]
        q = self.to_q(x).reshape(n, self.num_heads, self.head_dim)
        k = self.to_k(context[0]).reshape(s, self.num_heads, self.head_dim)
        v = self.to_v(context[0]).reshape(s, self.num_heads, self.head_dim)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        out = mx.fast.scaled_dot_product_attention(
            *(t.transpose(1, 0, 2)[None] for t in (q, k, v)), scale=self.head_dim**-0.5
        )
        return self.out_proj(out[0].transpose(1, 0, 2).reshape(n, -1))
