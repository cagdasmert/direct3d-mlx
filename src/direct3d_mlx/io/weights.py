"""Read checkpoint tensors and check them against a model's parameters.

Depends on: mlx; `WeightMismatchError` from errors. Tensor names are used as stored: the MLX
modules use the torch attribute names, so no renaming happens here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import mlx.core as mx

from direct3d_mlx.errors import WeightMismatchError


def read_safetensors(path: Path, *, dtype: mx.Dtype | None = None) -> dict[str, mx.array]:
    """All tensors of a `.safetensors` file, optionally cast to `dtype`."""
    if not path.exists():
        raise WeightMismatchError(f"{path}: missing")
    tensors = mx.load(str(path))
    if not isinstance(tensors, dict):
        raise WeightMismatchError(f"{path} is not a safetensors archive")
    if dtype is not None:
        tensors = {k: v.astype(dtype) for k, v in tensors.items()}
    return tensors


def check_one_to_one(
    expected: Mapping[str, tuple[int, ...]], tensors: Mapping[str, mx.array], *, source: str
) -> None:
    """Raise unless `tensors` has exactly the expected names, each with the expected shape."""
    missing = sorted(set(expected) - set(tensors))
    unused = sorted(set(tensors) - set(expected))
    wrong = sorted(
        f"{k}: {tuple(tensors[k].shape)} != {expected[k]}"
        for k in set(expected) & set(tensors)
        if tuple(tensors[k].shape) != tuple(expected[k])
    )
    if missing or unused or wrong:
        parts = [
            f"{label} ({len(items)}): {', '.join(items[:5])}{' ...' if len(items) > 5 else ''}"
            for label, items in (("missing", missing), ("unused", unused), ("shape", wrong))
            if items
        ]
        raise WeightMismatchError(f"{source}: " + "; ".join(parts))
