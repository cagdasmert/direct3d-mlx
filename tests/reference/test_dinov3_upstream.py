"""MLX image prep and DINOv3 against upstream (`prepare_image`, `DINOv3FeatureExtractor`)
and transformers' `DINOv3ViTModel`, with a tiny random config. Needs no downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

REF = Path(__file__).resolve().parents[2] / "reference"
sys.path[:0] = [str(REF / "shims"), str(REF / "upstream")]

from direct3d.models.image_encoder import DINOv3FeatureExtractor  # noqa: E402
from direct3d.utils.image import prepare_image  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import Normalize  # noqa: E402

from direct3d_mlx.core.dinov3 import DINOv3  # noqa: E402
from direct3d_mlx.core.image_prep import (  # noqa: E402
    composite_square,
    normalize,
    resize_bicubic_aa,
    resize_bilinear,
)
from direct3d_mlx.types import ViTConfig  # noqa: E402

TINY = dict(
    hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=32,
    num_register_tokens=4, patch_size=4, layer_norm_eps=1e-5, rope_theta=100.0,
    query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True,
    use_gated_mlp=True, hidden_act="silu",
)  # fmt: skip


def _cutout(h: int = 70, w: int = 45) -> np.ndarray:
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    rgba[:5, :, 3] = 0  # transparent border rows get cropped
    rgba[:, -3:, 3] = 0
    return rgba


def test_prep_matches_prepare_image_exactly() -> None:
    rgba = _cutout()
    want = prepare_image(Image.fromarray(rgba))[0].permute(1, 2, 0).numpy()
    got = resize_bilinear(composite_square(rgba))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("size", [512, 1024])
def test_bicubic_aa_matches_torch(size: int) -> None:
    image = np.random.default_rng(1).random((1536, 1536, 3), dtype=np.float32)
    t = torch.from_numpy(image).permute(2, 0, 1)[None]
    want = torch.nn.functional.interpolate(
        t, size=(size, size), mode="bicubic", align_corners=False, antialias=True
    )[0].permute(1, 2, 0)
    np.testing.assert_allclose(resize_bicubic_aa(image, size), want.numpy(), atol=2e-6)


def test_tiny_dinov3_matches_feature_extractor() -> None:
    torch.manual_seed(0)
    cfg = transformers.DINOv3ViTConfig(**TINY, image_size=32)
    backbone = transformers.DINOv3ViTModel(cfg).eval()
    with torch.no_grad():  # move layer scales and norms off their init
        for name, p in backbone.named_parameters():
            if "lambda1" in name or "norm" in name or "token" in name:
                noise = torch.randn_like(p)
                p.copy_(1 + 0.5 * noise if "norm.weight" in name else noise)
    extractor = DINOv3FeatureExtractor.__new__(DINOv3FeatureExtractor)
    torch.nn.Module.__init__(extractor)
    extractor.backbone = backbone
    extractor.normalize = Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

    image = np.random.default_rng(2).random((48, 48, 3), dtype=np.float32)
    want = extractor(torch.from_numpy(image).permute(2, 0, 1)[None], 32).numpy()

    ours = DINOv3(ViTConfig(**TINY))  # type: ignore[arg-type]
    weights = [
        (k.removeprefix("model."), mx.array(v.numpy())) for k, v in backbone.state_dict().items()
    ]
    ours.load_weights(weights, strict=True)
    got = np.array(ours(mx.array(normalize(resize_bicubic_aa(image, 32)))))
    assert got.shape == want.shape == (1, 4 + 1 + 64, 4 * 32)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
