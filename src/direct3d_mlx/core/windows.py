"""Shifted-window self-attention over sparse tokens. Port of upstream's `calc_window_partition`
and `sparse_windowed_scaled_dot_product_self_attention` (`direct3d/models/sparse_atten.py`).

Depends on: numpy, mlx. Upstream packs every window into one flash-attn varlen call. There are
at most 8 regular and 27 shifted windows, so this loops over them and calls the fused MLX SDPA
once per window: no padding and no masks. Token order inside a window does not change the
result, so ties in the sort need not match torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass(frozen=True, slots=True)
class WindowPartition:
    """Tokens sorted by window (`order`), its inverse, and the length of each non-empty window."""

    order: mx.array
    inverse: mx.array
    lengths: tuple[int, ...]


def window_partition(coords: np.ndarray, window_size: int, shift: int) -> WindowPartition:
    """Group tokens with coords `[N, 1 + dim]` (batch column first) into cubic windows.

    Spatial coords are offset by `shift` before integer division by `window_size`; the batch
    column keeps separate batch items in separate windows.
    """
    coords = np.asarray(coords, dtype=np.int64)
    shifted = coords.copy()
    shifted[:, 1:] += shift
    num_windows = [math.ceil((int(m) + 1) / window_size) for m in shifted[:, 1:].max(axis=0)]
    stride = np.cumprod([1, *num_windows[::-1]])[::-1]
    shifted[:, 1:] //= window_size
    window_id = (shifted * stride[None]).sum(axis=1)
    order = np.argsort(window_id, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    counts = np.bincount(window_id)
    return WindowPartition(
        order=mx.array(order.astype(np.int32)),
        inverse=mx.array(inverse.astype(np.int32)),
        lengths=tuple(int(c) for c in counts[counts > 0]),
    )


def windowed_attention(
    q: mx.array, k: mx.array, v: mx.array, partition: WindowPartition
) -> mx.array:
    """Full attention inside each window. `q`, `k`, `v` and the result are `[N, H, D]`."""
    scale = q.shape[-1] ** -0.5
    qs, ks, vs = (t[partition.order].transpose(1, 0, 2)[None] for t in (q, k, v))
    outs = []
    start = 0
    for length in partition.lengths:
        part = slice(start, start + length)
        outs.append(
            mx.fast.scaled_dot_product_attention(
                qs[:, :, part], ks[:, :, part], vs[:, :, part], scale=scale
            )
        )
        start += length
    out = mx.concatenate(outs, axis=2)[0].transpose(1, 0, 2)
    return out[partition.inverse]
