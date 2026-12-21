"""Sparse DiT denoiser of one cascade stage. Port of upstream's `SparseDiT`, `SparseDiTBlock` and
`TimestepEmbedder` (`direct3d/models/sparse_dit.py`).

Depends on: mlx and the sibling core modules `layers`, `decoder`; `DenoiserConfig` from types.
The camera head (`cam_channels`) is not ported: no released stage enables it.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.core.decoder import PixelAttentionDecoder
from direct3d_mlx.core.layers import MLP, Attention, CrossAttention, LayerNorm, TokenLayout
from direct3d_mlx.types import DenoiserConfig


def timestep_frequencies(t: mx.array, channels: int, *, max_period: float = 10000.0) -> mx.array:
    """Sinusoidal embedding `[B, channels]` (sin half then cos half) of timesteps `[B]`."""
    half = channels // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    args = t.astype(mx.float32)[:, None] * freqs[None, :]
    emb = mx.concatenate([mx.sin(args), mx.cos(args)], axis=-1)
    if channels % 2:
        emb = mx.pad(emb, [(0, 0), (0, 1)])
    return emb


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp = [
            nn.Linear(hidden_size, frequency_embedding_size),
            nn.GELU(),
            nn.Linear(frequency_embedding_size, hidden_size),
        ]

    def __call__(self, t: mx.array) -> mx.array:
        """Timesteps `[B]` → `[B, 1, hidden]`."""
        h = timestep_frequencies(t, self.hidden_size).astype(self.mlp[0].weight.dtype)
        h = self.mlp[2](nn.gelu(self.mlp[0](h)))
        return h[:, None, :]


class SparseDiTBlock(nn.Module):
    """adaLN-modulated window self-attention, image cross-attention and MLP; optional U-Net skip."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        context_dim: int,
        *,
        qkv_bias: bool,
        qk_norm: bool,
        skip_connection: bool,
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(hidden_size, affine=True)
        self.attn1 = Attention(hidden_size, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm2 = LayerNorm(hidden_size, affine=True)
        self.attn2 = CrossAttention(
            hidden_size, context_dim, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm
        )
        self.norm3 = LayerNorm(hidden_size, affine=True)
        self.has_skip = skip_connection
        if skip_connection:
            self.skip_norm = LayerNorm(hidden_size, affine=True)
            self.skip_linear = nn.Linear(2 * hidden_size, hidden_size)
        self.mlp = MLP(hidden_size)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size)]

    def __call__(
        self,
        x: mx.array,
        c: mx.array,
        context: mx.array,
        layout: TokenLayout,
        skip: mx.array | None = None,
    ) -> mx.array:
        """Tokens `x` `[N, hidden]`, time `c` `[1, 1, hidden]`, image `context` `[1, S, ctx]`."""
        if self.has_skip:
            if skip is None:
                raise ValueError("this block has a U-Net skip and needs its skip value")
            x = self.skip_norm(self.skip_linear(mx.concatenate([skip, x], axis=-1)))
        mod = self.adaLN_modulation[1](nn.silu(c[:, 0]))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(mod, 6, axis=1)
        h = self.norm1(x) * (1 + scale_msa) + shift_msa
        x = x + self.attn1(h, layout) * gate_msa
        x = x + self.attn2(self.norm2(x), context)
        h = self.norm3(x) * (1 + scale_mlp) + shift_mlp
        return x + self.mlp(h) * gate_mlp


class SparseDiT(nn.Module):
    """Noisy per-patch SDF `[N, patch**3]` + timestep + image context → denoised SDF in [-1, 1]."""

    def __init__(self, config: DenoiserConfig) -> None:
        super().__init__()
        if config.cam_channels:
            raise ValueError("the camera head is not ported (cam_channels must be 0)")
        self.config = config
        hidden = config.hidden_size
        self.x_embedder = nn.Linear(config.in_channels * config.patch_size**3, hidden)
        self.t_embedder = TimestepEmbedder(hidden, hidden * 4)
        self.blocks = [
            SparseDiTBlock(
                hidden,
                config.num_heads,
                config.context_dim,
                qkv_bias=config.qkv_bias,
                qk_norm=config.qk_norm,
                skip_connection=layer > config.depth // 2,
            )
            for layer in range(config.depth)
        ]
        self.decoder = PixelAttentionDecoder(
            config.in_channels,
            config.decoder_hidden_size,
            config.in_channels,
            hidden,
            config.num_decoder_blocks,
            config.patch_size,
            config.num_heads,
            qkv_bias=config.qkv_bias,
            qk_norm=config.qk_norm,
        )

    def embed_time(self, t: mx.array) -> mx.array:
        """Timestep in [0, 1] `[1]` → conditioning `[1, 1, hidden]`."""
        return self.t_embedder(t * self.config.time_factor)

    def run_blocks(
        self, s: mx.array, c: mx.array, context: mx.array, layout: TokenLayout
    ) -> mx.array:
        """All transformer blocks with U-Net skips: the first half feeds the second, reversed."""
        half = self.config.depth // 2
        skips: list[mx.array] = []
        for layer, block in enumerate(self.blocks):
            s = block(s, c, context, layout, skips.pop() if layer > half else None)
            mx.eval(s)
            if layer < half:
                skips.append(s)
        return s

    def __call__(
        self, x: mx.array, t: mx.array, context: mx.array, layout: TokenLayout
    ) -> mx.array:
        cfg = self.config
        dtype = self.x_embedder.weight.dtype
        x, t, context = x.astype(dtype), t.astype(dtype), context.astype(dtype)
        s = self.run_blocks(self.x_embedder(x), self.embed_time(t), context, layout)
        voxels = x.reshape(-1, cfg.patch_size**3, cfg.in_channels)
        sdf = self.decoder(voxels, s, layout).squeeze(-1)
        return mx.clip(sdf, -1.0, 1.0)
