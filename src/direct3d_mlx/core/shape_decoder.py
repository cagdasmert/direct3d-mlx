"""VecShape's VAE decoder: shape latents → shape features → a signed field at query points.
Port of the MIT parts of `vecshape/models/decoder.py` at commit d92b1cb.

Depends on: mlx; `autocast` and `vecset_dit.mlp` from this package's core;
`ShapeDecoderConfig` from types. Attribute names follow the checkpoint (`x_embedder`,
`transformer.N.*`, `field.*`). The field attends densely: every query sees every shape
feature. Upstream instead keeps a third of the keys per spatial region ("region attention",
adapted from FlashVDM under its own licence); that is not part of this file, so the field
values here differ slightly from upstream's.
"""

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.core.autocast import LayerNorm, Linear, promote
from direct3d_mlx.core.vecset_dit import mlp, run
from direct3d_mlx.types import ShapeDecoderConfig

Attend = Callable[[mx.array, mx.array, mx.array], mx.array]
"""`(queries [B, Q, H, D], keys [B, M, H, D], values [B, M, H, D]) -> [B, Q, H, D]`."""


def dense_attention(queries: mx.array, keys: mx.array, values: mx.array) -> mx.array:
    """Plain softmax attention, cast to the values' dtype first (upstream's flash_attn call)."""
    q, k, v = (t.astype(values.dtype).transpose(0, 2, 1, 3) for t in (queries, keys, values))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    return out.transpose(0, 2, 1, 3)


def fourier_features(xyz: mx.array, num_freqs: int) -> mx.array:
    """`[..., 3]` → `[..., 3 * (2 * num_freqs + 1)]`: x, then sin, then cos of x·2^k."""
    frequencies = mx.power(2.0, mx.arange(num_freqs, dtype=mx.float32))
    angles = (xyz.astype(mx.float32)[..., None] * frequencies).reshape(*xyz.shape[:-1], -1)
    dtype = promote(xyz.dtype, mx.float32)
    return mx.concatenate([xyz.astype(dtype), mx.sin(angles), mx.cos(angles)], axis=-1)


def _split_heads(x: mx.array, heads: int, parts: int) -> list[mx.array]:
    """`[B, N, parts * W]` → `parts` arrays `[B, N, heads, W / heads]`, split inside each head."""
    b, n, _ = x.shape
    return list(mx.split(x.reshape(b, n, heads, -1), parts, axis=-1))


class DecoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, ratio: int, eps: float) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = LayerNorm(width, eps=eps)
        self.packed = Linear(width, 3 * width, bias=False)
        self.query_norm = LayerNorm(width // heads, eps=eps)
        self.key_norm = LayerNorm(width // heads, eps=eps)
        self.output = Linear(width, width)
        self.ff_norm = LayerNorm(width, eps=eps)
        self.ff = mlp(width, width * ratio)

    def __call__(self, x: mx.array) -> mx.array:
        q, k, v = _split_heads(self.packed(self.attention_norm(x)), self.heads, 3)
        attended = dense_attention(self.query_norm(q), self.key_norm(k), v)
        b, n = x.shape[:2]
        x = x + self.output(attended.reshape(b, n, -1))
        return x + run(self.ff, self.ff_norm(x))


class GeoDecoder(nn.Module):
    """The field: Fourier-embedded query points cross-attend to the shape features."""

    def __init__(self, config: ShapeDecoderConfig) -> None:
        super().__init__()
        w, eps = config.width, config.norm_eps
        self.heads = config.heads
        self.num_freqs = config.num_frequencies
        self.coordinate_input = Linear(3 * (2 * config.num_frequencies + 1), w)
        self.coordinate_norm = LayerNorm(w, eps=eps)
        self.norm0 = LayerNorm(w, eps=eps)
        self.query = Linear(w, w, bias=False)
        self.key_value = Linear(w, 2 * w, bias=False)
        self.query_norm = LayerNorm(w // config.heads, eps=eps)
        self.key_norm = LayerNorm(w // config.heads, eps=eps)
        self.output = Linear(w, w)
        self.norm1 = LayerNorm(w, eps=eps)
        self.ff = mlp(w, w * config.mlp_ratio)
        self.outlayer = [LayerNorm(w, eps=config.readout_eps), Linear(w, 1)]

    def keys(self, shape_features: mx.array) -> tuple[mx.array, mx.array]:
        """Normed keys and values `[B, M, H, D]`; depend only on the shape, so reusable."""
        key, value = _split_heads(self.key_value(self.norm0(shape_features)), self.heads, 2)
        return self.key_norm(key), value

    def __call__(
        self,
        xyz: mx.array,
        shape_features: mx.array | tuple[mx.array, mx.array],
        *,
        attend: Attend = dense_attention,
    ) -> mx.array:
        """Points `[B, Q, 3]` → field `[B, Q]`. Pass `keys(...)` instead of the features to
        reuse them across batches of points."""
        key, value = (
            shape_features if isinstance(shape_features, tuple) else self.keys(shape_features)
        )
        features = self.coordinate_input(fourier_features(xyz, self.num_freqs).astype(value.dtype))
        b, q = features.shape[:2]
        query = self.query(self.coordinate_norm(features)).reshape(b, q, self.heads, -1)
        attended = attend(self.query_norm(query), key, value)
        features = features + self.output(attended.reshape(b, q, -1))
        features = features + run(self.ff, self.norm1(features))
        return run(self.outlayer, features)[..., 0]


class ShapeVAEDecoder(nn.Module):
    def __init__(self, config: ShapeDecoderConfig) -> None:
        super().__init__()
        if config.width % config.heads:
            raise ValueError("Decoder width must be divisible by heads")
        self.config = config
        self.x_embedder = Linear(config.latent_dim, config.width)
        self.transformer = [
            DecoderBlock(config.width, config.heads, config.mlp_ratio, config.norm_eps)
            for _ in range(config.depth)
        ]
        self.field = GeoDecoder(config)

    def __call__(self, latents: mx.array) -> mx.array:
        """Shape latents `[B, N, latent_dim]` (already unscaled) → shape features `[B, N, W]`."""
        x = self.x_embedder(latents)
        for block in self.transformer:
            x = block(x)
            mx.eval(x)
        return x
