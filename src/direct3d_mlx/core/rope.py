"""3D rotary position embedding over sparse voxel coordinates. Port of upstream's
`SparseRotaryPositionEmbedder` (`direct3d/models/sparse_atten.py`).

Depends on: mlx. Upstream rotates with complex numbers; MLX has no complex view, so this keeps
the same pairing (channels `2m, 2m+1` form one complex value) with real cos/sin tables.
Phase `m` covers axis `m // freq_dim` at frequency `m % freq_dim`; leftover pairs are unrotated.
"""

from __future__ import annotations

import mlx.core as mx


def rope_tables(
    coords: mx.array, head_dim: int, *, freq: tuple[float, float] = (1.0, 10000.0)
) -> tuple[mx.array, mx.array]:
    """Cos and sin tables `[N, head_dim // 2]` (float32) for integer coords `[N, dim]`."""
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    n, dim = coords.shape
    half = head_dim // 2
    freq_dim = half // dim
    freqs = freq[0] / (freq[1] ** (mx.arange(freq_dim, dtype=mx.float32) / freq_dim))
    phases = (coords.astype(mx.float32)[:, :, None] * freqs[None, None, :]).reshape(n, -1)
    if phases.shape[1] < half:
        phases = mx.concatenate([phases, mx.zeros((n, half - phases.shape[1]))], axis=1)
    return mx.cos(phases), mx.sin(phases)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate `x` `[N, H, D]` by per-token tables `[N, D // 2]`; computed in float32."""
    n, h, d = x.shape
    pairs = x.astype(mx.float32).reshape(n, h, d // 2, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    rotated = mx.stack([a * c - b * s, a * s + b * c], axis=-1)
    return rotated.reshape(n, h, d).astype(x.dtype)
