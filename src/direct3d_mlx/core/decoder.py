"""Per-patch SDF decoder. Port of upstream's `PixelAttentionDecoder` (`direct3d/models/decoder.py`).

Depends on: mlx and the sibling core module `layers`. Each token's `patch_size**3` voxels get
their own small features; the per-voxel modulation is so wide (`patch**3 * 6 * channels` per
token) that it is computed and evaluated in chunks of tokens, as upstream does. Upstream computes
it twice (before and after attention); this keeps the four values the second pass needs
(`patch**3 * 4 * channels` per token, e.g. 2 GB at 61k tokens in fp16) and computes it once.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.core.layers import MLP, Attention, LayerNorm, TokenLayout

CHUNK = 1024


class DecoderFinalLayer(nn.Module):
    def __init__(self, channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = LayerNorm(channels, affine=False)
        self.linear = nn.Linear(channels, out_channels)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear(self.norm_final(x))


class PixelAttentionBlock(nn.Module):
    """Modulate voxels by their token, attend between compacted tokens, then a per-voxel MLP."""

    def __init__(
        self,
        channels: int,
        z_channels: int,
        patch_size: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        qk_norm: bool,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.patches = patch_size**3
        self.norm1 = LayerNorm(channels, affine=True)
        self.compact_proj = nn.Linear(self.patches * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, self.patches * channels)
        self.attn1 = Attention(z_channels, num_heads, qkv_bias=qkv_bias, qk_norm=qk_norm)
        self.norm2 = LayerNorm(channels, affine=True)
        self.mlp = MLP(channels)
        self.adaLN_modulation = [nn.SiLU(), nn.Linear(z_channels, self.patches * 6 * channels)]

    def _modulation(self, y: mx.array) -> mx.array:
        out: mx.array = self.adaLN_modulation[1](nn.silu(y))
        return out.reshape(-1, self.patches, 6, self.channels)

    def __call__(
        self, x: mx.array, y: mx.array, layout: TokenLayout, *, chunk: int = CHUNK
    ) -> mx.array:
        """`x` `[L, patches, channels]`, token features `y` `[L, z_channels]`."""
        compact, later = [], []
        for start in range(0, x.shape[0], chunk):
            part = slice(start, start + chunk)
            mod = self._modulation(y[part])
            normalized = (1 + mod[:, :, 1]) * self.norm1(x[part]) + mod[:, :, 0]
            compact.append(self.compact_proj(normalized.reshape(normalized.shape[0], -1)))
            later.append(mx.contiguous(mod[:, :, 2:]))  # a copy, so the first two can be freed
            mx.eval(compact[-1], later[-1])
        attended = self.attn1(mx.concatenate(compact), layout)
        out = []
        for i, start in enumerate(range(0, x.shape[0], chunk)):
            part = slice(start, start + chunk)
            gate, shift, scale, mlp_gate = (later[i][:, :, k] for k in range(4))
            unproj = self.compact_unproj(attended[part]).reshape(-1, self.patches, self.channels)
            residual = x[part] + gate * unproj
            out.append(residual + mlp_gate * self.mlp((1 + scale) * self.norm2(residual) + shift))
            later[i] = mx.array(0)  # release this chunk's modulation
            mx.eval(out[-1])
        return mx.concatenate(out)


class PixelAttentionDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        z_channels: int,
        num_res_blocks: int,
        patch_size: int,
        num_heads: int,
        *,
        qkv_bias: bool,
        qk_norm: bool,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = [
            PixelAttentionBlock(
                model_channels,
                z_channels,
                patch_size,
                num_heads,
                qkv_bias=qkv_bias,
                qk_norm=qk_norm,
            )
            for _ in range(num_res_blocks)
        ]
        self.final_layer = DecoderFinalLayer(model_channels, out_channels)

    def __call__(self, x: mx.array, c: mx.array, layout: TokenLayout) -> mx.array:
        """Noisy voxels `x` `[L, patches, in]` and tokens `c` `[L, z]` → `[L, patches, out]`."""
        h = self.input_proj(x)
        for block in self.res_blocks:
            h = block(h, c, layout)
        out: mx.array = self.final_layer(h)
        return out
