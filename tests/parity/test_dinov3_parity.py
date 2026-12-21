"""DINOv3 context parity against the fp32 Mac reference, from the input image file onwards.

Slow: loads the 3.4 GB fp32 encoder. Compares `stage{512,1024}/context` of every reference in
`DIRECT3D_REF_DIR` (default `reference/out/ref`) named in `DIRECT3D_DINO_IDS` (default "2,6").
Encoder dir: `DIRECT3D_DINOV3_DIR`, else `modelctl path facebook/dinov3-vith16plus-...`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from direct3d_mlx.io.images import read_rgba
from direct3d_mlx.pipeline import encode_image, load_image_encoder

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]
REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
IDS = os.environ.get("DIRECT3D_DINO_IDS", "2,6").split(",")
TOL = 1e-4


def _encoder_dir() -> Path | None:
    if "DIRECT3D_DINOV3_DIR" in os.environ:
        return Path(os.environ["DIRECT3D_DINOV3_DIR"])
    if shutil.which("modelctl") is None:
        return None
    out = subprocess.run(["modelctl", "path", REPO], capture_output=True, text=True, check=False)
    return Path(out.stdout.strip()) if out.returncode == 0 else None


@pytest.fixture(scope="module")
def encoder() -> Any:
    d = _encoder_dir()
    if d is None or not (d / "model.safetensors").exists():
        pytest.skip("DINOv3 weights not found")
    return load_image_encoder(d, dtype=mx.float32)


@pytest.mark.parametrize("name", IDS)
@pytest.mark.parametrize("stage", ["512", "1024"])
def test_context(encoder: Any, name: str, stage: str) -> None:
    ref_dir = Path(os.environ.get("DIRECT3D_REF_DIR", ROOT / "reference/out/ref"))
    if not (ref_dir / f"{name}.npz").exists():
        pytest.skip(f"no reference {name}")
    meta = json.loads((ref_dir / f"{name}.json").read_text())
    want = np.load(ref_dir / f"{name}.npz")[f"stage{stage}/context"]
    got = np.array(encode_image(encoder, read_rgba(Path(meta["image"])), int(stage)))
    assert got.shape == want.shape
    err = np.abs(got - want).max() / np.abs(want).max()
    assert err < TOL, f"max rel err {err:.2e}"
