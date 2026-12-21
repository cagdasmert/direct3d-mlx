"""DINOv3 ViT image encoder (ViT-H/16+ in Direct3D-V3). Port of transformers'
`DINOv3ViTModel` (5.19) plus upstream's `DINOv3FeatureExtractor`, which concatenates the
final-norm outputs of blocks 4, 8, 16 and 32 into a `4 * hidden` context per token.

Depends on: mlx; `ViTConfig` from types. Attribute names follow the checkpoint
(`embeddings.*`, `layer.N.*`, `norm.*`), so its tensors load with no renaming. One image per
call; tokens are CLS, the registers, then patches in row-major order.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.types import ViTConfig

FEATURE_LAYERS = (4, 8, 16, 32)


def rope_tables(rows: int, cols: int, head_dim: int, theta: float) -> tuple[mx.array, mx.array]:
    """Cos/sin `[rows * cols, head_dim]` from patch centres normalised to [-1, 1] (y, then x)."""
    inv_freq = 1.0 / theta ** mx.arange(0, 1, 4 / head_dim, dtype=mx.float32)
    ys = (mx.arange(rows, dtype=mx.float32) + 0.5) / rows * 2 - 1
    xs = (mx.arange(cols, dtype=mx.float32) + 0.5) / cols * 2 - 1
    coords = mx.stack(
        [mx.repeat(ys, cols), mx.tile(xs, rows)], axis=1
    )  # [P, 2], same order as meshgrid(ij).flatten
    angles = (2 * math.pi * coords[:, :, None] * inv_freq[None, None, :]).reshape(rows * cols, -1)
    angles = mx.concatenate([angles, angles], axis=1)
    return mx.cos(angles), mx.sin(angles)


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class PatchEmbed(nn.Module):
    """Stride-`p` conv as a matmul; keeps the torch weight layout `[D, 3, p, p]`."""

    def __init__(self, channels: int, hidden: int, patch: int) -> None:
        super().__init__()
        self.patch = patch
        self.weight = mx.zeros((hidden, channels, patch, patch))
        self.bias = mx.zeros((hidden,))

    def __call__(self, pixels: mx.array) -> mx.array:
        """`[H, W, C]` → `[(H/p)(W/p), D]`."""
        p = self.patch
        h, w, c = pixels.shape
        patches = pixels.reshape(h // p, p, w // p, p, c).transpose(0, 2, 4, 1, 3)
        flat = patches.reshape((h // p) * (w // p), c * p * p)
        return mx.addmm(self.bias, flat, self.weight.reshape(self.weight.shape[0], -1).T)


class Embeddings(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.cls_token = mx.zeros((1, 1, d))
        self.mask_token = mx.zeros((1, 1, d))  # training only; kept so the checkpoint maps 1:1
        self.register_tokens = mx.zeros((1, config.num_register_tokens, d))
        self.patch_embeddings = PatchEmbed(3, d, config.patch_size)

    def __call__(self, pixels: mx.array) -> mx.array:
        patches = self.patch_embeddings(pixels.astype(self.patch_embeddings.weight.dtype))
        return mx.concatenate([self.cls_token[0], self.register_tokens[0], patches], axis=0)


class SelfAttention(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.heads = config.num_attention_heads
        self.q_proj = nn.Linear(d, d, bias=config.query_bias)
        self.k_proj = nn.Linear(d, d, bias=config.key_bias)
        self.v_proj = nn.Linear(d, d, bias=config.value_bias)
        self.o_proj = nn.Linear(d, d, bias=config.proj_bias)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n, d = x.shape
        hd = d // self.heads

        def heads(t: mx.array) -> mx.array:
            return t.reshape(n, self.heads, hd).transpose(1, 0, 2)  # [H, N, hd]

        q, k, v = heads(self.q_proj(x)), heads(self.k_proj(x)), heads(self.v_proj(x))
        prefix = n - cos.shape[0]  # CLS + registers are not rotated
        c, s = cos.astype(x.dtype), sin.astype(x.dtype)

        def rotate(t: mx.array) -> mx.array:
            body = t[:, prefix:]
            return mx.concatenate([t[:, :prefix], body * c + _rotate_half(body) * s], axis=1)

        out = mx.fast.scaled_dot_product_attention(
            rotate(q)[None], rotate(k)[None], v[None], scale=hd**-0.5
        )
        return self.o_proj(out[0].transpose(1, 0, 2).reshape(n, d))


class LayerScale(nn.Module):
    def __init__(self, dims: int) -> None:
        super().__init__()
        self.lambda1 = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.lambda1


class GatedMLP(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        d, i, b = config.hidden_size, config.intermediate_size, config.mlp_bias
        self.gate_proj = nn.Linear(d, i, bias=b)
        self.up_proj = nn.Linear(d, i, bias=b)
        self.down_proj = nn.Linear(i, d, bias=b)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attention = SelfAttention(config)
        self.layer_scale1 = LayerScale(config.hidden_size)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = GatedMLP(config)
        self.layer_scale2 = LayerScale(config.hidden_size)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.layer_scale1(self.attention(self.norm1(x), cos, sin))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class DINOv3(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        if not config.use_gated_mlp or config.hidden_act != "silu":
            raise ValueError("only the gated SiLU MLP variant (ViT-H/16+) is ported")
        self.config = config
        self.embeddings = Embeddings(config)
        self.layer = [Layer(config) for _ in range(config.num_hidden_layers)]
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(
        self, pixels: mx.array, *, feature_layers: tuple[int, ...] = FEATURE_LAYERS
    ) -> mx.array:
        """Normalised pixels `[H, W, 3]` → `[1, tokens, len(feature_layers) * hidden]`.

        `feature_layers` counts blocks from 1; each output goes through the final norm.
        """
        cfg = self.config
        h, w = pixels.shape[0] // cfg.patch_size, pixels.shape[1] // cfg.patch_size
        cos, sin = rope_tables(h, w, cfg.head_dim, cfg.rope_theta)
        x = self.embeddings(pixels)
        features = []
        for depth, layer in enumerate(self.layer[: max(feature_layers)], start=1):
            x = layer(x, cos, sin)
            if depth in feature_layers:
                features.append(self.norm(x))
            mx.eval(x, *features)
        return mx.concatenate(features, axis=-1)[None]
