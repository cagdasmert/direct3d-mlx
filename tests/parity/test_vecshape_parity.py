"""VecShape blocks with the released weights against upstream torch on the CPU, float32.

Slow: loads DINOv2-L (1.2 GB) and VecShape (15 GB DiT, 2.4 GB decoder) in both frameworks, one
model at a time. Needs the reference group and the cloned VecShape code. Weights:
`DIRECT3D_VECSHAPE_DIR` / `DIRECT3D_DINOV2_DIR`, else `modelctl path`. The image is input 2 of
the reference set (`reference/out/coarse/2_coarse.json`).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("cv2")

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]
VECSHAPE_CODE = ROOT / "reference" / "third_party" / "VecShape"
if not (VECSHAPE_CODE / "vecshape").is_dir():
    pytest.skip("VecShape code not cloned", allow_module_level=True)
sys.path[:0] = [str(ROOT / "reference" / "shims"), str(VECSHAPE_CODE)]

from PIL import Image  # noqa: E402
from torchvision.transforms import functional as vision  # noqa: E402
from vecshape.models import ShapeVAEDecoder as TorchDecoder  # noqa: E402
from vecshape.models import VecSetDiT as TorchDiT  # noqa: E402
from vecshape.models.checkpoint import load_model  # noqa: E402
from vecshape.utils.image import IMAGENET_MEAN, IMAGENET_STD, prepare_image  # noqa: E402

from direct3d_mlx.core.image_prep import vecshape_pixels  # noqa: E402
from direct3d_mlx.io.images import read_rgba  # noqa: E402
from direct3d_mlx.pipeline import load_dinov2, load_shape_decoder, load_vecshape  # noqa: E402


def _snapshot(env: str, repo: str) -> Path:
    if env in os.environ:
        return Path(os.environ[env])
    if shutil.which("modelctl") is None:
        pytest.skip("modelctl not found")
    out = subprocess.run(["modelctl", "path", repo], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        pytest.skip(f"{repo} not downloaded")
    return Path(out.stdout.strip())


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got - want).max() / np.abs(want).max())


@pytest.fixture(scope="module")
def vecshape_dir() -> Path:
    return _snapshot("DIRECT3D_VECSHAPE_DIR", "wushuang98/VecShape")


@pytest.fixture(scope="module")
def image() -> np.ndarray:
    meta = json.loads((ROOT / "reference/out/coarse/2_coarse.json").read_text())
    return read_rgba(Path(meta["image"]))


@pytest.fixture(scope="module")
def cond(image: np.ndarray) -> np.ndarray:
    """Torch DINOv2 features of input 2 `[1, 1370, 1024]`, upstream's path from the image."""
    model_dir = _snapshot("DIRECT3D_DINOV2_DIR", "facebook/dinov2-large")
    ref = transformers.AutoModel.from_pretrained(model_dir).eval()
    pixels = prepare_image(Image.fromarray(image, "RGBA"), "cpu", {}, None)
    pixels = vision.normalize(
        vision.resize(pixels, [518, 518], antialias=True), IMAGENET_MEAN, IMAGENET_STD
    )
    with torch.no_grad():
        want = ref(pixels).last_hidden_state.numpy()
    del ref
    gc.collect()
    for dtype, tol in ((mx.float32, 1e-4), (mx.float16, 2e-2)):
        ours = load_dinov2(model_dir, dtype=dtype)
        got = np.array(ours(mx.array(vecshape_pixels(image))))
        err = _rel(got, want)
        print(f"DINOv2 {dtype}: max rel err {err:.2e}")
        assert err < tol, f"DINOv2 {dtype}: max rel err {err:.2e}"
        del ours
        mx.clear_cache()
    return want


def test_dinov2(cond: np.ndarray) -> None:
    assert cond.shape == (1, 1370, 1024)


def test_dit_forward(vecshape_dir: Path, cond: np.ndarray) -> None:
    gen = torch.Generator().manual_seed(2026)
    x = torch.randn(1, 4096, 64, generator=gen)
    t = torch.tensor([0.5])
    config = json.loads((vecshape_dir / "dit/config.json").read_text())
    ref = load_model(TorchDiT, config, vecshape_dir / "dit/model.safetensors")
    with torch.no_grad():
        want = ref(x, t, torch.from_numpy(cond)).numpy()
    del ref
    gc.collect()
    models = load_vecshape(vecshape_dir, dtype=mx.float32)
    got = np.array(models.dit(mx.array(x.numpy()), mx.array(t.numpy()), mx.array(cond)))
    err = _rel(got, want)
    print(f"DiT fp32 forward: max rel err {err:.2e}")
    assert err < 1e-4


def test_decoder_and_field(vecshape_dir: Path) -> None:
    vae = json.loads((vecshape_dir / "vae_decoder/config.json").read_text())
    gen = torch.Generator().manual_seed(7)
    latents = torch.randn(1, 4096, 64, generator=gen) / vae["latent_scale"]
    xyz = (torch.rand(1, 20_000, 3, generator=gen) * 2 - 1) * vae["mesh"]["bounds"]
    weights = vecshape_dir / "vae_decoder/model.safetensors"
    ref = load_model(TorchDecoder, vae["architecture"], weights)
    with torch.no_grad():
        features = ref(latents)
        region = ref.field(xyz, features).numpy()
        ref.field.key_divisor = 1  # keeps every key: plain dense attention
        dense = ref.field(xyz, features).numpy()
    del ref
    gc.collect()
    decoder = load_shape_decoder(vecshape_dir, dtype=mx.float32)
    got_features = decoder(mx.array(latents.numpy()))
    err = _rel(np.array(got_features), features.numpy())
    print(f"decoder fp32: max rel err {err:.2e}")
    assert err < 1e-4
    got = np.array(decoder.field(mx.array(xyz.numpy()), got_features))
    err = _rel(got, dense)
    print(f"field fp32 (dense) : max rel err {err:.2e}")
    assert err < 1e-4
    flips = float(np.mean(np.sign(region) != np.sign(dense)))
    print(
        f"region vs dense field: max abs {np.abs(region - dense).max():.3e}, "
        f"mean abs {np.abs(region - dense).mean():.3e}, sign flips {flips:.2e}"
    )
