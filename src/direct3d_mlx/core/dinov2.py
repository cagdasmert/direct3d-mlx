"""DINOv2 ViT image encoder (ViT-L/14 in VecShape). Port of transformers' `Dinov2Model`
(5.19) returning `last_hidden_state`: the final LayerNorm over CLS plus every patch token.

Depends on: mlx; `autocast` and `PatchEmbed` from this package's core; `Dinov2Config` from
types. Attribute names follow the checkpoint (`embeddings.*`, `encoder.layer.N.*`,
`layernorm.*`), so its tensors load with no renaming. Position embeddings are used as stored,
so the input must be `image_size` square (518 for VecShape); interpolation is not ported.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from direct3d_mlx.core.autocast import LayerNorm, Linear, gelu, linear_parameters, promote
from direct3d_mlx.core.dinov3 import LayerScale, PatchEmbed
from direct3d_mlx.types import Dinov2Config


class PatchEmbeddings(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.projection = PatchEmbed(3, config.hidden_size, config.patch_size)

    def __call__(self, pixels: mx.array) -> mx.array:
        return self.projection(pixels)


class Embeddings(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        d, side = config.hidden_size, config.image_size // config.patch_size
        self.cls_token = mx.zeros((1, 1, d))
        self.mask_token = mx.zeros((1, d))  # training only; kept so the checkpoint maps 1:1
        self.position_embeddings = mx.zeros((1, 1 + side * side, d))
        self.patch_embeddings = PatchEmbeddings(config)

    def __call__(self, pixels: mx.array) -> mx.array:
        patches = self.patch_embeddings(pixels)
        dtype = promote(patches.dtype, self.cls_token.dtype)
        tokens = mx.concatenate([self.cls_token[0].astype(dtype), patches.astype(dtype)], axis=0)
        if tokens.shape[0] != self.position_embeddings.shape[1]:
            raise ValueError(
                f"{tokens.shape[0] - 1} patches, but the position table holds "
                f"{self.position_embeddings.shape[1] - 1}; resize the image to the model's size"
            )
        return tokens + self.position_embeddings[0]


class SelfAttention(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        d, bias = config.hidden_size, config.qkv_bias
        self.heads = config.num_attention_heads
        self.query = Linear(d, d, bias=bias)
        self.key = Linear(d, d, bias=bias)
        self.value = Linear(d, d, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        n, d = x.shape
        hd = d // self.heads

        def heads(t: mx.array) -> mx.array:
            return t.reshape(n, self.heads, hd).transpose(1, 0, 2)[None]

        out = mx.fast.scaled_dot_product_attention(
            heads(self.query(x)), heads(self.key(x)), heads(self.value(x)), scale=hd**-0.5
        )
        return out[0].transpose(1, 0, 2).reshape(n, d)


class SelfOutput(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.dense = Linear(config.hidden_size, config.hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.dense(x)


class AttentionBlock(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.attention = SelfAttention(config)
        self.output = SelfOutput(config)

    def __call__(self, x: mx.array) -> mx.array:
        return self.output(self.attention(x))


class MLP(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        d = config.hidden_size
        self.fc1 = Linear(d, d * config.mlp_ratio)
        self.fc2 = Linear(d * config.mlp_ratio, d)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(gelu(self.fc1(x)))


class Layer(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        d, eps = config.hidden_size, config.layer_norm_eps
        self.norm1 = LayerNorm(d, eps=eps)
        self.attention = AttentionBlock(config)
        self.layer_scale1 = LayerScale(d)
        self.norm2 = LayerNorm(d, eps=eps)
        self.mlp = MLP(config)
        self.layer_scale2 = LayerScale(d)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.layer_scale1(self.attention(self.norm1(x))) + x
        return self.layer_scale2(self.mlp(self.norm2(x))) + x


class Encoder(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.layer = [Layer(config) for _ in range(config.num_hidden_layers)]


class DINOv2(nn.Module):
    def __init__(self, config: Dinov2Config) -> None:
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.encoder = Encoder(config)
        self.layernorm = LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def __call__(self, pixels: mx.array) -> mx.array:
        """Normalised pixels `[S, S, 3]` → float32 `[1, 1 + (S/p)², hidden]`."""
        x = self.embeddings(pixels)
        for layer in self.encoder.layer:
            x = layer(x)
            mx.eval(x)
        return self.layernorm(x)[None]


def low_precision_parameters(model: DINOv2) -> set[str]:
    """Parameters autocast runs in float16: every Linear and the patch projection."""
    return linear_parameters(model, kinds=(nn.Linear, PatchEmbed))
