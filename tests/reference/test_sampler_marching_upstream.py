"""MLX sampler and sparse marching cubes against upstream's `sample_x0` and `sparse_mc_infer`.

Runs only with the `reference` group (torch). Tiny random denoiser; no downloads.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

REF = Path(__file__).resolve().parents[2] / "reference"
sys.path[:0] = [str(REF / "shims"), str(REF / "upstream")]
sys.path.insert(0, str(Path(__file__).parent))

from direct3d.schedulers import sample_x0 as upstream_sample  # noqa: E402
from direct3d.utils.sparse_mc import sparse_mc_infer  # noqa: E402
from test_dit_upstream import _coords, _models  # noqa: E402

from direct3d_mlx.core.layers import token_layout  # noqa: E402
from direct3d_mlx.core.marching import sparse_marching_cubes  # noqa: E402
from direct3d_mlx.core.sampler import sample_x0, timesteps  # noqa: E402
from direct3d_mlx.types import SamplingConfig  # noqa: E402


def torch_noise(seed: int, shape: tuple[int, ...]) -> Iterator[mx.array]:
    """The draws upstream makes from `torch.Generator().manual_seed(seed)`, in order."""
    g = torch.Generator().manual_seed(seed)
    while True:
        yield mx.array(torch.randn(shape, generator=g).numpy())


def test_timesteps_match_torch_linspace() -> None:
    for steps in (4, 15, 50):
        want = torch.linspace(0.0, 1.0, steps + 1).numpy()
        np.testing.assert_array_equal(timesteps(steps), want)


@pytest.mark.parametrize("guidance", [1.0, 4.0])
def test_sampler_matches_upstream(guidance: float) -> None:
    """Without CFG every value is within 1e-4. With CFG x4 on this random tiny model, a few
    rounding-sensitive values drift up to ~1e-3 over five steps (also when the unconditional
    branch runs on every step, so the skip outside the window is not the cause)."""
    ref, ours = _models()
    coords = _coords()
    cond = torch.randn(1, 7, 32, generator=torch.Generator().manual_seed(3))
    kw = dict(steps=5, guidance_scale=guidance, cfg_interval=(0.1, 0.9))
    with torch.no_grad():
        want = upstream_sample(
            ref, coords, cond, torch.Generator().manual_seed(7), patch_size=8, **kw
        ).numpy()
    layout = token_layout(coords.numpy(), head_dim=16, window_size=4, shift_window=2)
    got = sample_x0(
        lambda x, t, c: ours(x, t, c, layout),
        mx.array(cond.numpy()),
        torch_noise(7, (len(coords), 512)),
        sampling=SamplingConfig(**kw),  # type: ignore[arg-type]
    )
    err = np.abs(np.array(got) - want)
    if guidance == 1.0:
        assert err.max() < 1e-4
    else:
        assert np.median(err) < 1e-6 and np.quantile(err, 0.999) < 1e-4 and err.max() < 3e-3


@pytest.mark.parametrize("threshold", [0.0, 0.1])
def test_marching_cubes_matches_upstream(threshold: float) -> None:
    coords = _coords()[:, 1:]
    idx = coords.long() * 8
    i = torch.arange(512)
    offs = torch.stack((i // 64, i // 8 % 8, i % 8), 1)
    pos = (idx[:, None] + offs) / 63 - 0.5
    g = torch.Generator().manual_seed(4)
    sdf = (pos.norm(dim=-1) - 0.42 + 0.02 * torch.randn(pos.shape[:2], generator=g)).float()
    v_want, f_want = sparse_mc_infer(sdf, coords, 64, 8, mc_threshold=threshold)
    v, f = sparse_marching_cubes(
        sdf.numpy(), coords.numpy(), resolution=64, patch_size=8, threshold=threshold,
        max_hole_edge=None,  # the vendored version has no limit
    )  # fmt: skip
    np.testing.assert_array_equal(f, f_want.numpy())
    np.testing.assert_array_equal(v, v_want.numpy())
