"""VecShape's image-conditioned DiT over a set of shape latents. Port of
`vecshape/models/vecset_dit.py` (MIT) at commit d92b1cb.

Depends on: mlx; `autocast` from this package's core; `VecSetDiTConfig` from types. Attribute
names follow the checkpoint (`x_embedder`, `t_embedder.mlp.N`, `layers.N.*`, `output_norm`,
`out_proj`). Dense attention; upstream's `flash_attn_func` becomes fused SDPA.
"""

from __future__ import annotations

import math
from typing import cast

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.core.autocast import LayerNorm, Linear, RMSNorm, gelu, promote
from direct3d_mlx.types import VecSetDiTConfig


class GELU(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return gelu(x)


def mlp(width: int, hidden: int) -> list[nn.Module]:
    """`[Linear, GELU, Linear]`, named `N.0` / `N.2` like upstream's `nn.Sequential`."""
    return [Linear(width, hidden), GELU(), Linear(hidden, width)]


def run(layers: list[nn.Module], x: mx.array) -> mx.array:
    for layer in layers:
        x = layer(x)
    return x


def timestep_features(t: mx.array, channels: int, max_period: int) -> mx.array:
    """`[B]` → `[B, channels]` sin then cos (upstream `Timesteps`, shift 0, scale 1)."""
    half = channels // 2
    exponent = -math.log(max_period) * mx.arange(half, dtype=mx.float32) / half
    angles = t.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    return mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, hidden: int, max_period: int) -> None:
        super().__init__()
        self.width, self.max_period = width, max_period
        self.mlp = mlp(width, hidden)

    def __call__(self, t: mx.array) -> mx.array:
        dtype = cast("Linear", self.mlp[0]).weight.dtype
        freq = timestep_features(t, self.width, self.max_period).astype(dtype)
        return run(self.mlp, freq)[:, None]


class Attention(nn.Module):
    """Self- (`context=None`) or cross-attention with per-head RMS-normed queries and keys.

    Upstream concatenates the projections and splits them *per head*: head h's query, key and
    value are consecutive `head_dim` slices of the concatenation's h-th `n * head_dim` chunk.
    """

    def __init__(self, width: int, heads: int, context_width: int, eps: float) -> None:
        super().__init__()
        self.heads, self.channels = heads, width // heads
        self.query = Linear(width, width, bias=False)
        self.key = Linear(context_width, width, bias=False)
        self.value = Linear(context_width, width, bias=False)
        self.query_norm = RMSNorm(self.channels, eps=eps)
        self.key_norm = RMSNorm(self.channels, eps=eps)
        self.output = Linear(width, width)

    def _unpack(self, *projections: mx.array) -> list[mx.array]:
        packed = mx.concatenate(list(projections), axis=-1)
        b, n, _ = packed.shape
        packed = packed.reshape(b, n, self.heads, len(projections) * self.channels)
        return list(mx.split(packed, len(projections), axis=-1))

    def __call__(self, x: mx.array, context: mx.array | None = None) -> mx.array:
        query = self.query(x)
        if context is None:
            query, key, value = self._unpack(query, self.key(x), self.value(x))
        else:
            b, n, _ = query.shape
            query = query.reshape(b, n, self.heads, self.channels)
            key, value = self._unpack(self.key(context), self.value(context))
        query = self.query_norm(query).astype(value.dtype)
        key = self.key_norm(key).astype(value.dtype)
        out = mx.fast.scaled_dot_product_attention(
            query.transpose(0, 2, 1, 3),
            key.transpose(0, 2, 1, 3),
            value.transpose(0, 2, 1, 3),
            scale=self.channels**-0.5,
        )
        b, _, n, _ = out.shape
        return self.output(out.transpose(0, 2, 1, 3).reshape(b, n, -1))


class VecSetDiTBlock(nn.Module):
    def __init__(self, config: VecSetDiTConfig, *, skip: bool) -> None:
        super().__init__()
        w, eps = config.width, config.norm_eps
        if skip:
            self.skip_linear = Linear(2 * w, w)
            self.skip_norm = LayerNorm(w, eps=eps)
        self.skip = skip
        self.norm0 = LayerNorm(w, eps=eps)
        self.norm1 = LayerNorm(w, eps=eps)
        self.norm2 = LayerNorm(w, eps=eps)
        self.self_attn = Attention(w, config.heads, w, eps)
        self.cross_attn = Attention(w, config.heads, config.context_width, eps)
        self.ff = mlp(w, w * config.mlp_ratio)

    def __call__(self, x: mx.array, context: mx.array, skip: mx.array | None = None) -> mx.array:
        if self.skip:
            if skip is None:
                raise ValueError("this block needs the matching skip activation")
            dtype = promote(skip.dtype, x.dtype)
            joined = mx.concatenate([skip.astype(dtype), x.astype(dtype)], axis=-1)
            x = self.skip_norm(self.skip_linear(joined))
        x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), context)
        return x + run(self.ff, self.norm2(x))


class VecSetDiT(nn.Module):
    def __init__(self, config: VecSetDiTConfig) -> None:
        super().__init__()
        if config.width % config.heads or config.width % 2:
            raise ValueError("DiT width must be even and divisible by heads")
        self.config = config
        self.midpoint = config.depth // 2
        w = config.width
        self.x_embedder = Linear(config.latent_dim, w)
        self.t_embedder = TimestepEmbedder(w, w * config.mlp_ratio, config.time_period)
        self.layers = [VecSetDiTBlock(config, skip=i > self.midpoint) for i in range(config.depth)]
        self.output_norm = LayerNorm(w, eps=config.norm_eps)
        self.out_proj = Linear(w, config.latent_dim)

    def __call__(self, x: mx.array, t: mx.array, context: mx.array) -> mx.array:
        """Latents `[B, N, latent_dim]`, times `[B]` in [0, 1], context `[B, M, context_width]`
        → velocity `[B, N, latent_dim]` in the Linear weights' dtype."""
        h = mx.concatenate([self.t_embedder(t), self.x_embedder(x)], axis=1)
        skips: list[mx.array] = []
        for index, layer in enumerate(self.layers):
            h = layer(h, context, skips.pop() if index > self.midpoint else None)
            if index < self.midpoint:
                skips.append(h)
            mx.eval(h)
        return self.out_proj(self.output_norm(h)[:, 1:])
