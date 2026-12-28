"""Per-block parity of the MLX 512 stage against the fp32 Mac reference (`--dump-blocks`).

Slow: loads the 5 GB fp32 stage and a ~2 GB reference `.npz`. Each block is fed the reference
input of that block, so errors do not compound; `chain` runs all blocks from the start.
Paths: `DIRECT3D_REF_NPZ` (default `reference/out/ref/2.npz`) and `DIRECT3D_V3_DIR` (default:
`modelctl path wushuang98/Direct3D-V3`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from direct3d_mlx.core.layers import token_layout
from direct3d_mlx.pipeline import load_denoiser

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-4


def _model_dir() -> Path | None:
    if "DIRECT3D_V3_DIR" in os.environ:
        return Path(os.environ["DIRECT3D_V3_DIR"])
    if shutil.which("modelctl") is None:
        return None
    out = subprocess.run(
        ["modelctl", "path", "wushuang98/Direct3D-V3"], capture_output=True, text=True, check=False
    )
    return Path(out.stdout.strip()) if out.returncode == 0 else None


def rel(got: mx.array, want: np.ndarray) -> float:
    return float(np.abs(np.array(got, dtype=np.float32) - want).max() / np.abs(want).max())


@pytest.fixture(scope="module")
def ref() -> Any:
    path = Path(os.environ.get("DIRECT3D_REF_NPZ", ROOT / "reference/out/ref/2.npz"))
    if not path.exists():
        pytest.skip(f"no reference dump at {path}")
    z = np.load(path)
    if "blocks/block0" not in z.files:
        pytest.skip(f"{path} has no block dumps (rerun with --dump-blocks)")
    return z


@pytest.fixture(scope="module")
def stage(ref: Any) -> Any:
    d = _model_dir()
    if d is None or not (d / "shape_transformers_512/model.safetensors").exists():
        pytest.skip("Direct3D-V3 weights not found")
    model = load_denoiser(d / "shape_transformers_512", dtype=mx.float32)
    cfg = model.config
    layout = token_layout(
        ref["blocks/in.index"].astype(np.int32),
        head_dim=cfg.head_dim,
        window_size=cfg.window_size,
        shift_window=cfg.shift_window,
    )
    return model, layout


def test_embedders(ref: Any, stage: Any) -> None:
    model, _ = stage
    assert rel(model.embed_time(mx.array(ref["blocks/in.t"])), ref["blocks/t_embedder"]) < TOL
    x = model.x_embedder(mx.array(ref["blocks/in.latents"]))
    assert rel(x, ref["blocks/x_embedder"]) < TOL


@pytest.mark.parametrize("i", range(17))
def test_block(ref: Any, stage: Any, i: int) -> None:
    model, layout = stage
    half = model.config.depth // 2
    x = ref["blocks/x_embedder"] if i == 0 else ref[f"blocks/block{i - 1}"]
    skip = mx.array(ref[f"blocks/block{2 * half - i}"]) if i > half else None
    c = mx.array(ref["blocks/t_embedder"])
    out = model.blocks[i](mx.array(x), c, mx.array(ref["blocks/in.cond"]), layout, skip)
    assert rel(out, ref[f"blocks/block{i}"]) < TOL


def test_decoder(ref: Any, stage: Any) -> None:
    model, layout = stage
    x = mx.array(ref["blocks/in.latents"]).reshape(-1, 512, 1)
    out = model.decoder(x, mx.array(ref["blocks/block16"]), layout)
    assert rel(out, ref["blocks/decoder"]) < TOL


def test_chain(ref: Any, stage: Any) -> None:
    model, layout = stage
    sdf = model(
        mx.array(ref["blocks/in.latents"]),
        mx.array(ref["blocks/in.t"]),
        mx.array(ref["blocks/in.cond"]),
        layout,
    )
    want = np.clip(ref["blocks/decoder"][..., 0], -1, 1)
    assert rel(sdf, want) < 10 * TOL


def test_sampler_15_steps(ref: Any, stage: Any) -> None:
    """All 15 steps at 512 with CFG, replaying the reference's torch noise, vs `stage512/sdf`."""
    torch = pytest.importorskip("torch")
    from direct3d_mlx.core.sampler import sample_x0
    from direct3d_mlx.pipeline import load_stage_config

    model, layout = stage
    want = ref["stage512/sdf"]
    gen = torch.Generator().manual_seed(2026 + 512)  # the dump's noise: seed + stage

    def noise() -> Any:
        while True:
            yield mx.array(torch.randn(want.shape, generator=gen).numpy())

    sampling = load_stage_config(_model_dir() / "shape_transformers_512").sampling  # type: ignore[operator]
    got = np.array(
        sample_x0(
            lambda x, t, c: model(x, t, c, layout),
            mx.array(ref["stage512/context"]),
            noise(),
            sampling=sampling,
        )
    )
    err = np.abs(got - want)
    sign_flips = np.mean(np.sign(got) != np.sign(want))
    print(f"\nsampler: max {err.max():.2e} median {np.median(err):.1e} sign flips {sign_flips:.1e}")
    assert np.median(err) < 1e-5 and sign_flips < 1e-4


@pytest.mark.parametrize(("res", "threshold"), [("512", 0.1), ("1024", 0.0)])
def test_marching_cubes(ref: Any, res: str, threshold: float) -> None:
    from direct3d_mlx.core.marching import sparse_marching_cubes

    v, f = sparse_marching_cubes(
        ref[f"stage{res}/sdf"],
        ref[f"stage{res}/coords"][:, 1:],
        resolution=int(res),
        patch_size=8,
        threshold=threshold,
        max_hole_edge=None,  # the reference fills every hole
    )
    assert np.array_equal(f, ref[f"stage{res}/faces"])
    assert np.abs(v - ref[f"stage{res}/vertices"]).max() < 1e-6
