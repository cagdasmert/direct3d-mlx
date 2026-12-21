"""End-to-end run of reference/dump_reference.py with tiny random weights (no downloads)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")
transformers = pytest.importorskip("transformers")

REF = Path(__file__).resolve().parents[2] / "reference"
sys.path[:0] = [str(REF)]

import dump_reference  # noqa: E402
from direct3d.models.sparse_dit import SparseDiT  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

DENOISER = dict(
    in_channels=1, hidden_size=64, context_dim=32, depth=3, num_heads=4, patch_size=8,
    decoder_hidden_size=4, num_decoder_blocks=1, window_size=32, shift_window=16,
    time_factor=1000, qk_norm=True, qkv_bias=False,
)  # fmt: skip


def _fixtures(tmp: Path) -> tuple[Path, Path, Path, Path]:
    torch.manual_seed(0)
    model_dir = tmp / "model"
    stage = model_dir / "shape_transformers_512"
    stage.mkdir(parents=True)
    config = {
        "resolution": 512, "mc_threshold": 0.0, "image_size": 64, "denoiser": DENOISER,
        "sampling": {"steps": 2, "guidance_scale": 4.0, "cfg_interval": [0.1, 0.9]},
    }  # fmt: skip
    (stage / "config.json").write_text(json.dumps(config))
    save_file(SparseDiT(**DENOISER).state_dict(), str(stage / "model.safetensors"))

    enc_cfg = transformers.DINOv3ViTConfig(
        hidden_size=8, num_hidden_layers=32, num_attention_heads=2, intermediate_size=16,
        patch_size=16, num_register_tokens=4,
    )  # fmt: skip
    encoder = tmp / "encoder"
    transformers.DINOv3ViTModel(enc_cfg).save_pretrained(encoder)

    yy, xx = np.mgrid[:64, :64]
    alpha = (((yy - 32) ** 2 + (xx - 32) ** 2) < 400).astype(np.uint8) * 255
    rgba = np.dstack([np.full((64, 64, 3), 180, np.uint8), alpha])
    image = tmp / "obj.png"
    Image.fromarray(rgba, "RGBA").save(image)
    coarse = tmp / "obj.obj"
    trimesh.creation.icosphere(subdivisions=3).export(coarse)
    return model_dir, encoder, image, coarse


@pytest.mark.slow  # ~2.5 min: the whole torch reference at 512 on CPU
def test_dump_reference_end_to_end(tmp_path: Path) -> None:
    model_dir, encoder, image, coarse = _fixtures(tmp_path)
    out = tmp_path / "out"
    dump_reference.main([
        "--image", str(image), "--coarse", str(coarse), "--out", str(out),
        "--model", str(model_dir), "--encoder", str(encoder), "--resolution", "512",
        "--max-tokens", "4000", "--device", "cpu", "--dump-blocks",
    ])  # fmt: skip
    data = np.load(out / "obj.npz")
    meta = json.loads((out / "obj.json").read_text())
    tokens = meta["stages"]["512"]["tokens"]
    assert 0 < tokens <= 4000
    assert data["stage512/sdf"].shape == (tokens, 512)
    assert data["stage512/context"].shape[-1] == 32
    assert data["blocks/in.latents"].shape == (tokens, 512)
    assert {f"blocks/block{i}" for i in range(3)} <= set(data.files)
    # 1 initial draw + 1 per step, all the latent shape
    assert meta["stages"]["512"]["noise_draws"] == [[tokens, 512]] * 3
    # noise is reproducible from the seed alone
    g = torch.Generator().manual_seed(2026 + 512)
    np.testing.assert_array_equal(torch.randn(tokens, 512, generator=g).numpy(),
                                  data["blocks/in.latents"])  # fmt: skip
