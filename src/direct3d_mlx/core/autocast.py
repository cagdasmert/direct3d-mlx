"""Layers whose dtype flow matches torch autocast: matmuls in the Linear weights' dtype, norms in
float32, everything else promoting as torch does.

Depends on: mlx. Upstream VecShape runs under `torch.autocast(float16)` with its norm, embedding
and layer-scale parameters left in float32. Autocast casts every Linear input to float16 and
returns float32 from every LayerNorm, so a residual stream turns float32 as soon as a norm
output is added to it. Storing only Linear weights in the compute dtype (`linear_parameters`
names them) and using these layers reproduces that exactly; with float32 weights it is plain
float32.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def promote(*dtypes: mx.Dtype) -> mx.Dtype:
    """The dtype MLX (and torch) promote these floating dtypes to."""
    return sum((mx.zeros((), dtype=d) for d in dtypes[1:]), mx.zeros((), dtype=dtypes[0])).dtype


class Linear(nn.Linear):
    """`nn.Linear` that casts its input to the weight dtype first, as autocast does."""

    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(x.astype(self.weight.dtype))


class LayerNorm(nn.Module):
    """LayerNorm in float32 with a float32 result (autocast's `layer_norm`)."""

    def __init__(self, dims: int, *, eps: float, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        if affine:
            self.weight = mx.ones((dims,))
            self.bias = mx.zeros((dims,))
        self.affine = affine

    def __call__(self, x: mx.array) -> mx.array:
        w = self.weight.astype(mx.float32) if self.affine else None
        b = self.bias.astype(mx.float32) if self.affine else None
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, self.eps)


class RMSNorm(nn.Module):
    """RMSNorm with a weight, in float32 with a float32 result."""

    def __init__(self, dims: int, *, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight.astype(mx.float32), self.eps)


def gelu(x: mx.array) -> mx.array:
    """Exact (erf) GELU computed in float32 and returned in the input dtype, like torch's."""
    return nn.gelu(x.astype(mx.float32)).astype(x.dtype)


def linear_parameters(
    model: nn.Module, *, kinds: tuple[type[nn.Module], ...] = (nn.Linear,)
) -> set[str]:
    """Dotted names of the parameters of every `kinds` module (the ones autocast runs low)."""
    names: set[str] = set()
    for prefix, module in model.named_modules():
        if isinstance(module, kinds):
            names.update(f"{prefix}.{k}" if prefix else k for k in module)
    return names
