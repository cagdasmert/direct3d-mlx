"""MLX VecShape pieces against upstream VecShape (d92b1cb) and transformers' `Dinov2Model`, on
tiny random configs in float32. Needs no downloads, only the cloned VecShape code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("cv2")

REF = Path(__file__).resolve().parents[2] / "reference"
if not (REF / "third_party" / "VecShape" / "vecshape").is_dir():
    pytest.skip("VecShape code not cloned", allow_module_level=True)
sys.path[:0] = [str(REF / "shims"), str(REF / "third_party" / "VecShape")]

from PIL import Image  # noqa: E402
from torchvision.transforms import functional as vision  # noqa: E402
from vecshape.models import ShapeVAEDecoder as TorchDecoder  # noqa: E402
from vecshape.models import VecSetDiT as TorchDiT  # noqa: E402
from vecshape.schedulers import sample_velocity as torch_sample  # noqa: E402
from vecshape.utils.image import IMAGENET_MEAN, IMAGENET_STD, prepare_image  # noqa: E402

from direct3d_mlx.core.dinov2 import DINOv2  # noqa: E402
from direct3d_mlx.core.flow_sampler import sample_velocity  # noqa: E402
from direct3d_mlx.core.image_prep import vecshape_pixels  # noqa: E402
from direct3d_mlx.core.shape_decoder import ShapeVAEDecoder  # noqa: E402
from direct3d_mlx.core.vecset_dit import VecSetDiT  # noqa: E402
from direct3d_mlx.types import Dinov2Config, ShapeDecoderConfig, VecSetDiTConfig  # noqa: E402

DIT = dict(latent_dim=8, width=32, context_width=16, heads=2, depth=5, mlp_ratio=2)
VAE = dict(latent_dim=8, width=32, heads=2, depth=2, mlp_ratio=2, num_frequencies=3,
           key_divisor=1, coarse_stride=1, fine_stride=1)  # fmt: skip


# transformers 5 renames DINOv2's attention on load; the checkpoint (and the MLX port) keep these.
CHECKPOINT_NAMES = {
    ".attention.q_proj.": ".attention.attention.query.",
    ".attention.k_proj.": ".attention.attention.key.",
    ".attention.v_proj.": ".attention.attention.value.",
    ".attention.o_proj.": ".attention.output.dense.",
}


def _checkpoint_name(name: str) -> str:
    for new, old in CHECKPOINT_NAMES.items():
        name = name.replace(new, old)
    return name


def _load(model: object, module: torch.nn.Module) -> None:
    tensors = [
        (_checkpoint_name(k), mx.array(v.detach().float().numpy()))
        for k, v in module.state_dict().items()
    ]
    model.load_weights(tensors, strict=True)  # type: ignore[attr-defined]


def _randomise(module: torch.nn.Module, seed: int) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2 + (1.0 if p.ndim == 1 else 0.0))
    return module.eval()


def test_prep_matches_upstream() -> None:
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (90, 61, 4), dtype=np.uint8)
    rgba[:7, :, 3] = 0
    rgba[:, -4:, 3] = 0
    pixels = prepare_image(Image.fromarray(rgba, "RGBA"), "cpu", {}, None)
    pixels = vision.resize(pixels, [518, 518], antialias=True)
    want = vision.normalize(pixels, IMAGENET_MEAN, IMAGENET_STD)[0].permute(1, 2, 0).numpy()
    got = vecshape_pixels(rgba)
    np.testing.assert_allclose(got, want, atol=5e-5)  # float32 summation order


def test_dinov2_matches_transformers() -> None:
    cfg = transformers.Dinov2Config(
        hidden_size=32, num_attention_heads=2, num_hidden_layers=3, patch_size=14,
        image_size=42, layer_norm_eps=1e-6, mlp_ratio=4, qkv_bias=True, layerscale_value=0.5,
    )  # fmt: skip
    ref = _randomise(transformers.Dinov2Model(cfg), 1)
    ours = DINOv2(Dinov2Config.from_dict(cfg.to_dict()))
    _load(ours, ref)
    pixels = torch.randn(1, 3, 42, 42, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        want = ref(pixels).last_hidden_state.numpy()
    got = np.array(ours(mx.array(pixels[0].permute(1, 2, 0).numpy())))
    np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)


def _dit() -> tuple[torch.nn.Module, VecSetDiT]:
    ref = _randomise(TorchDiT(**DIT), 3)
    ours = VecSetDiT(VecSetDiTConfig(**DIT))  # type: ignore[arg-type]
    _load(ours, ref)
    return ref, ours


def test_dit_forward_matches_upstream() -> None:
    ref, ours = _dit()
    gen = torch.Generator().manual_seed(4)
    x, c = torch.randn(2, 9, 8, generator=gen), torch.randn(2, 5, 16, generator=gen)
    t = torch.tensor([0.25, 0.75])
    with torch.no_grad():
        want = ref(x, t, c).numpy()
    got = np.array(ours(mx.array(x.numpy()), mx.array(t.numpy()), mx.array(c.numpy())))
    np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("steps", "guidance"), [(6, 5.0), (4, 0.0), (1, 3.0)])
def test_sampler_matches_upstream(steps: int, guidance: float) -> None:
    ref, ours = _dit()
    gen = torch.Generator().manual_seed(5)
    latents, cond = torch.randn(1, 9, 8, generator=gen), torch.randn(1, 5, 16, generator=gen)
    seen: list[tuple[int, int]] = []
    with torch.no_grad():
        want = torch_sample(
            ref, latents, torch.cat([cond, torch.zeros_like(cond)]), steps=steps,
            guidance_scale=guidance, training_timesteps=1000,
        ).numpy()  # fmt: skip
    got = sample_velocity(
        ours, mx.array(latents.numpy()), mx.array(cond.numpy()), steps=steps,
        guidance_scale=guidance, training_timesteps=1000, on_step=lambda *a: seen.append(a),
    )  # fmt: skip
    np.testing.assert_allclose(np.array(got), want, atol=1e-4, rtol=1e-4)
    assert seen == [(i, steps) for i in range(1, steps + 1)]


def test_decoder_and_field_match_upstream() -> None:
    ref = _randomise(TorchDecoder(**VAE), 6)
    ours = ShapeVAEDecoder(ShapeDecoderConfig(**VAE))  # type: ignore[arg-type]
    _load(ours, ref)
    gen = torch.Generator().manual_seed(7)
    latents = torch.randn(1, 11, 8, generator=gen)
    xyz = torch.rand(1, 40, 3, generator=gen) * 2 - 1
    with torch.no_grad():
        features = ref(latents)
        field = ref.field(xyz, features).numpy()  # key_divisor 1: every key kept, i.e. dense
    got_features = ours(mx.array(latents.numpy()))
    np.testing.assert_allclose(np.array(got_features), features.numpy(), atol=1e-4, rtol=1e-4)
    got = ours.field(mx.array(xyz.numpy()), got_features)
    np.testing.assert_allclose(np.array(got), field, atol=1e-4, rtol=1e-4)
    keys = ours.field.keys(got_features)
    np.testing.assert_allclose(np.array(ours.field(mx.array(xyz.numpy()), keys)), field, atol=1e-4)
