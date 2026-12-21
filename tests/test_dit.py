from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.core.layers import token_layout
from direct3d_mlx.core.rope import apply_rope, rope_tables
from direct3d_mlx.core.windows import window_partition, windowed_attention
from direct3d_mlx.errors import WeightMismatchError
from direct3d_mlx.io.weights import check_one_to_one
from direct3d_mlx.types import DenoiserConfig

RNG = np.random.default_rng(0)


def _coords(n: int, grid: int) -> np.ndarray:
    flat = RNG.choice(grid**3, size=n, replace=False)
    zyx = np.stack(np.unravel_index(flat, (grid,) * 3), axis=1)
    return np.concatenate([np.zeros((n, 1), int), zyx], axis=1).astype(np.int32)


def test_rope_matches_complex_rotation() -> None:
    coords = _coords(20, 8)[:, 1:]
    x = RNG.standard_normal((20, 2, 16)).astype(np.float32)
    cos, sin = rope_tables(mx.array(coords), 16)
    got = np.array(apply_rope(mx.array(x), cos, sin))
    freqs = 1.0 / 10000 ** (np.arange(2) / 2)
    angles = (coords[:, :, None] * freqs).reshape(20, -1)  # 6 rotated pairs
    angles = np.concatenate([angles, np.zeros((20, 2))], axis=1)  # 2 unrotated pairs
    z = (x[..., 0::2] + 1j * x[..., 1::2]) * np.exp(1j * angles)[:, None]
    want = np.stack([z.real, z.imag], axis=-1).reshape(x.shape)
    np.testing.assert_allclose(got, want, atol=1e-5)


@pytest.mark.parametrize("shift", [0, 2])
def test_windowed_attention_is_masked_dense_attention(shift: int) -> None:
    coords = _coords(60, 8)
    part = window_partition(coords, 4, shift)
    assert sum(part.lengths) == 60
    q, k, v = (RNG.standard_normal((60, 2, 8)).astype(np.float32) for _ in range(3))
    got = np.array(windowed_attention(mx.array(q), mx.array(k), mx.array(v), part))
    win = ((coords[:, 1:] + shift) // 4) @ np.array([100, 10, 1])
    scores = np.einsum("nhd,mhd->hnm", q, k) / np.sqrt(8)
    scores = np.where(win[None, :, None] == win[None, None, :], scores, -np.inf)
    w = np.exp(scores - scores.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    np.testing.assert_allclose(got, np.einsum("hnm,mhd->nhd", w, v), atol=1e-5)


def test_tiny_denoiser_runs_and_clamps() -> None:
    cfg = DenoiserConfig(
        in_channels=1, hidden_size=32, context_dim=16, depth=3, num_heads=4, patch_size=4,
        decoder_hidden_size=4, num_decoder_blocks=1, qk_norm=True, qkv_bias=False,
        window_size=4, shift_window=2, time_factor=1000,
    )  # fmt: skip
    model = SparseDiT(cfg)
    coords = _coords(30, 8)
    layout = token_layout(coords, head_dim=8, window_size=4, shift_window=2)
    out = model(mx.random.normal((30, 64)), mx.array([0.5]), mx.random.normal((1, 5, 16)), layout)
    assert out.shape == (30, 64)
    assert float(mx.abs(out).max()) <= 1.0


def test_weight_check_reports_missing_unused_and_shape() -> None:
    expected = {"a": (2,), "b": (3,)}
    with pytest.raises(WeightMismatchError, match=r"missing \(1\): b.*unused \(1\): c"):
        check_one_to_one(expected, {"a": mx.zeros(2), "c": mx.zeros(1)}, source="x")
    with pytest.raises(WeightMismatchError, match=r"shape \(1\): b: \(4,\) != \(3,\)"):
        check_one_to_one(expected, {"a": mx.zeros(2), "b": mx.zeros(4)}, source="x")
    check_one_to_one(expected, {"a": mx.zeros(2), "b": mx.zeros(3)}, source="x")
