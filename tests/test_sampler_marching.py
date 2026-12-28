from __future__ import annotations

import base64
from collections.abc import Iterator

import mlx.core as mx
import numpy as np
import pytest

from direct3d_mlx.core.marching import sparse_marching_cubes
from direct3d_mlx.core.mc_cases import CASES
from direct3d_mlx.core.sampler import guidance_at, mlx_noise, sample_x0, timesteps
from direct3d_mlx.errors import EmptyVolumeError, NonFiniteError
from direct3d_mlx.types import SamplingConfig

SAMPLING = SamplingConfig(steps=4, guidance_scale=3.0, cfg_interval=(0.1, 0.9))


def test_timesteps_and_guidance_window() -> None:
    t = timesteps(15)
    assert t[0] == 0 and t[-1] == 1 and len(t) == 16 and t.dtype == np.float32
    scales = [guidance_at(float(x), SamplingConfig(15, 4.0, (0.1, 0.9))) for x in t[:-1]]
    assert scales == [1.0, 1.0] + [4.0] * 12 + [1.0]


def test_sampler_mixes_guidance_and_noise() -> None:
    calls: list[float] = []

    def denoise(latents: mx.array, t: mx.array, context: mx.array) -> mx.array:
        calls.append(float(t[0]))
        return mx.full(latents.shape, 0.2 if float(context.sum()) else 0.1)

    def noise() -> Iterator[mx.array]:
        while True:
            yield mx.ones((3, 2))

    out = sample_x0(denoise, mx.ones((1, 2, 2)), noise(), sampling=SAMPLING)
    # last step: t_next = 1, so only the prediction survives: 0.1 + 3 (0.2 - 0.1), unclamped
    np.testing.assert_allclose(np.array(out), 0.4, rtol=1e-6)
    assert calls == [0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75]  # step 0 outside the window


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_sampler_stops_at_the_first_non_finite_prediction(bad: float) -> None:
    def denoise(latents: mx.array, t: mx.array, _context: mx.array) -> mx.array:
        out = mx.full(latents.shape, 0.1)
        if float(t[0]) >= 0.5:
            out[1, 0] = bad  # one value is enough; clamping would hide the infinity
        return out

    done: list[int] = []
    with pytest.raises(NonFiniteError, match="step 3 of 4"):
        sample_x0(denoise, mx.ones((1, 2, 2)), mlx_noise((3, 2), seed=0), sampling=SAMPLING,
                  on_step=lambda i, _n: done.append(i))  # fmt: skip
    assert done == [1, 2]


def test_mlx_noise_is_seeded() -> None:
    a, b = mlx_noise((4,), seed=1), mlx_noise((4,), seed=1)
    first, second = next(a), next(a)
    assert mx.array_equal(first, next(b)) and not mx.array_equal(first, second)


def _sphere_patches(res: int, patch: int, radius: float) -> tuple[np.ndarray, np.ndarray]:
    grid = res // patch
    coords = np.stack(np.meshgrid(*(np.arange(grid),) * 3, indexing="ij"), -1).reshape(-1, 3)
    i = np.arange(patch**3)
    offs = np.stack((i // patch**2, i // patch % patch, i % patch), 1)
    pos = (coords[:, None] * patch + offs) / (res - 1) - 0.5
    return (np.linalg.norm(pos, axis=-1) - radius).astype(np.float32), coords


def test_marching_cubes_closes_a_sphere() -> None:
    sdf, coords = _sphere_patches(32, 8, 0.3)
    v, f = sparse_marching_cubes(sdf, coords, resolution=32, patch_size=8, threshold=0.0)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 0.3, atol=0.01)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all()


def test_marching_cubes_without_surface_raises() -> None:
    sdf, coords = _sphere_patches(16, 8, 0.3)
    with pytest.raises(EmptyVolumeError):
        sparse_marching_cubes(sdf + 1, coords, resolution=16, patch_size=8, threshold=0.0)


def test_case_table_matches_scikit_image() -> None:
    """The copied table must stay identical to the one upstream reads from scikit-image."""
    lut = pytest.importorskip("skimage.measure._marching_cubes_lewiner_luts")
    shape, encoded = lut.CASESCLASSIC
    want = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(shape)
    np.testing.assert_array_equal(np.array(CASES, dtype=np.int8), want)


def test_marching_cubes_leaves_large_holes_open_by_default() -> None:
    sdf, coords = _sphere_patches(64, 8, 0.4)
    kept = coords[:, 2] < 6  # cut the top off: one round hole about 0.6 across
    kw = dict(resolution=64, patch_size=8, threshold=0.0)

    def longest(limit: dict[str, float | None]) -> float:
        v, f = sparse_marching_cubes(sdf[kept], coords[kept], **kw, **limit)  # type: ignore[arg-type]
        t = v[f]
        return float(np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max())

    assert longest({"max_hole_edge": None}) > 0.30  # filled across, as before
    assert longest({}) < 0.05  # upstream's 0.30 limit
