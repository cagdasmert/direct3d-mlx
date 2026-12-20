"""End-to-end run of reference/make_coarse.py on a tiny random VecShape and DINOv2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("cv2")

REFERENCE = Path(__file__).resolve().parents[2] / "reference"
if not (REFERENCE / "third_party" / "VecShape" / "vecshape").is_dir():
    pytest.skip("VecShape code not cloned", allow_module_level=True)
sys.path.insert(0, str(REFERENCE))

import make_coarse  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from vecshape.models import ShapeVAEDecoder, VecSetDiT  # noqa: E402

DIT = {"latent_dim": 8, "width": 32, "context_width": 16, "heads": 2, "depth": 3, "mlp_ratio": 2}
VAE = {
    "architecture": {
        "latent_dim": 8,
        "width": 32,
        "heads": 2,
        "depth": 1,
        "mlp_ratio": 2,
        "num_frequencies": 2,
        "key_divisor": 1,
        "coarse_stride": 1,
        "fine_stride": 1,
    },
    "latent_scale": 1.0,
    "latent_shift": 0.0,
    "mesh": {
        "resolution": 32,
        "min_resolution": 8,
        "tiles_per_axis": 2,
        "query_budget": 4096,
        "spatial_bins": 2,
        "bounds": 1.01,
        "band_width": 0.95,
        "iso_level": 0.0,
    },
}


def _save(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, path)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    model = root / "vecshape"
    _save(VecSetDiT(**DIT), model / "dit" / "model.safetensors")
    _save(ShapeVAEDecoder(**VAE["architecture"]), model / "vae_decoder" / "model.safetensors")
    (model / "dit" / "config.json").write_text(json.dumps(DIT))
    (model / "vae_decoder" / "config.json").write_text(json.dumps(VAE))
    (model / "config.json").write_text(json.dumps({"model_index": "model_index.json"}))
    index = {
        "dit": "dit",
        "vae_decoder": "vae_decoder",
        "conditioning": {"model": "facebook/dinov2-large", "image_size": 28, "canvas_size": 64},
        "sampling": {
            "num_latents": 16,
            "steps": 3,
            "guidance_scale": 5.0,
            "training_timesteps": 1000,
        },
    }
    (model / "model_index.json").write_text(json.dumps(index))

    encoder = root / "dinov2"
    config = transformers.Dinov2Config(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        image_size=28,
        patch_size=14,
    )
    transformers.Dinov2Model(config).save_pretrained(encoder)

    yy, xx = np.mgrid[:30, :40]
    alpha = (((yy - 15) ** 2 + (xx - 20) ** 2) < 120).astype(np.uint8) * 255
    rgba = np.dstack([np.full((30, 40, 3), (200, 80, 40), np.uint8), alpha])
    image = root / "7.png"
    from PIL import Image

    Image.fromarray(rgba, "RGBA").save(image)
    manifest = root / "inputs.json"
    manifest.write_text(json.dumps({"inputs": [{"id": 7, "rgb": "7.png"}]}))
    return {"root": root, "model": model, "encoder": encoder, "image": image, "manifest": manifest}


def _run(tiny: dict[str, Path], out: Path, *extra: str) -> dict[str, object]:
    make_coarse.main(
        [
            "--model",
            str(tiny["model"]),
            "--encoder",
            str(tiny["encoder"]),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            *extra,
        ]
    )
    return json.loads((out / "7_coarse.json").read_text())


def test_manifest_run_writes_mesh_and_metadata(tiny: dict[str, Path], tmp_path: Path) -> None:
    meta = _run(tiny, tmp_path, "--manifest", str(tiny["manifest"]), "--images", str(tiny["root"]))
    assert meta["faces"] > 0
    assert meta["noise_draws"] == [[1, 16, 8]]
    assert 0.5 < meta["transparent_fraction"] < 0.95
    assert meta["latents"] == 16 and meta["steps"] == 3 and meta["guidance"] == 5.0
    assert make_coarse.VecShapePipeline.to.__qualname__ == "VecShapePipeline.to"  # restored
    assert make_coarse.vs_pipeline.torch is torch
    lines = (tmp_path / "7_coarse.obj").read_text().splitlines()
    assert sum(line.startswith("f ") for line in lines) == meta["faces"]


def test_same_seed_same_mesh_and_skip_existing(tiny: dict[str, Path], tmp_path: Path) -> None:
    a = _run(tiny, tmp_path / "a", "--image", str(tiny["image"]))
    b = _run(tiny, tmp_path / "b", "--image", str(tiny["image"]))
    assert a["obj_sha256"] == b["obj_sha256"]
    before = (tmp_path / "a" / "7_coarse.json").stat().st_mtime_ns
    _run(tiny, tmp_path / "a", "--image", str(tiny["image"]))
    assert (tmp_path / "a" / "7_coarse.json").stat().st_mtime_ns == before
    c = _run(tiny, tmp_path / "a", "--image", str(tiny["image"]), "--seed", "1", "--force")
    assert c["obj_sha256"] != a["obj_sha256"]


def test_rejects_rgb_input(tiny: dict[str, Path], tmp_path: Path) -> None:
    from PIL import Image

    rgb = tmp_path / "rgb.png"
    Image.new("RGB", (8, 8)).save(rgb)
    with pytest.raises(SystemExit, match="not RGBA"):
        _run(tiny, tmp_path, "--image", str(rgb), "--name", "7")
