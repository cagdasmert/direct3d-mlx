"""The cascade and the CLI end to end on tiny random weights saved like the real snapshots."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import trimesh
from mlx.utils import tree_flatten
from PIL import Image

from direct3d_mlx.cli import main
from direct3d_mlx.core.dinov2 import DINOv2
from direct3d_mlx.core.dinov3 import DINOv3
from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.core.shape_decoder import ShapeVAEDecoder
from direct3d_mlx.core.vecset_dit import VecSetDiT
from direct3d_mlx.errors import EmptyVolumeError
from direct3d_mlx.io.hub import denoiser_files
from direct3d_mlx.io.images import read_rgba
from direct3d_mlx.io.meshio import read_mesh
from direct3d_mlx.pipeline import (
    coarse_mesh,
    generate,
    load_denoiser,
    load_dinov2,
    load_image_encoder,
    load_vecshape,
)
from direct3d_mlx.types import (
    DenoiserConfig,
    Dinov2Config,
    ShapeDecoderConfig,
    VecSetDiTConfig,
    ViTConfig,
)

STAGES = (32, 64)
VIT = ViTConfig(
    hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=32,
    num_register_tokens=4, patch_size=4, layer_norm_eps=1e-5, rope_theta=100.0,
    query_bias=True, key_bias=False, value_bias=True, proj_bias=True, mlp_bias=True,
    use_gated_mlp=True, hidden_act="silu",
)  # fmt: skip


def _save(model: object, path: Path) -> None:
    mx.save_safetensors(str(path), dict(tree_flatten(model.parameters())))  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path, Path]:
    root = tmp_path_factory.mktemp("tiny")
    model_dir, encoder_dir = root / "d3", root / "dino"
    mx.random.seed(0)
    for stage in STAGES:
        cfg = DenoiserConfig(
            in_channels=1, hidden_size=16, context_dim=4 * VIT.hidden_size, depth=3, num_heads=2,
            patch_size=8, decoder_hidden_size=2, num_decoder_blocks=1, qk_norm=True,
            qkv_bias=False, window_size=stage // 16, shift_window=stage // 32, time_factor=1000,
        )  # fmt: skip
        stage_dir = model_dir / f"shape_transformers_{stage}"
        stage_dir.mkdir(parents=True)
        config = {
            "resolution": stage, "mc_threshold": 0.0, "image_size": 32, "denoiser": asdict(cfg),
            "sampling": {"steps": 2, "guidance_scale": 2.0, "cfg_interval": [0.0, 1.0]},
        }  # fmt: skip
        (stage_dir / "config.json").write_text(json.dumps(config))
        _save(SparseDiT(cfg), stage_dir / "model.safetensors")
    encoder_dir.mkdir()
    (encoder_dir / "config.json").write_text(json.dumps(asdict(VIT)))
    _save(DINOv3(VIT), encoder_dir / "model.safetensors")
    rgba = np.zeros((40, 30, 4), np.uint8)
    rgba[5:35, 5:25] = 200
    Image.fromarray(rgba).save(root / "cut.png")
    trimesh.creation.icosphere(subdivisions=2).export(root / "coarse.obj")
    return model_dir, encoder_dir, root / "cut.png", root / "coarse.obj"


def test_generate_runs_each_stage(dirs: tuple[Path, Path, Path, Path]) -> None:
    model_dir, encoder_dir, image, coarse = dirs
    mesh = trimesh.load(coarse, process=False)
    seen: list[tuple[int, int, int]] = []
    result = generate(
        read_rgba(image), np.asarray(mesh.vertices), np.asarray(mesh.faces),
        model_dir=model_dir, encoder=load_image_encoder(encoder_dir, dtype=mx.float32),
        stages=STAGES, max_tokens=10_000, seed=0, dtype=mx.float32,
        noise=None, on_step=lambda *a: seen.append(a),
    )  # fmt: skip
    assert [s.resolution for s in result.stages] == list(STAGES)
    assert seen == [(32, 1, 2), (32, 2, 2), (64, 1, 2), (64, 2, 2)]
    assert set(result.stages[0].seconds) == {"voxelize", "encode", "load", "sample", "mc"}
    assert result.faces is result.stages[-1].faces
    assert len(result.faces) and np.abs(result.vertices).max() <= 0.5


def test_cli_reports_a_missing_stage(
    dirs: tuple[Path, Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir, encoder_dir, image, coarse = dirs
    out = tmp_path / "out.glb"
    argv = [str(image), "--coarse", str(coarse), "-o", str(out), "--resolution", "512",
            "--dtype", "fp32", "--model-dir", str(model_dir),
            "--encoder-dir", str(encoder_dir)]  # fmt: skip
    assert main(argv) == 1  # the tiny snapshot has no 512 stage
    assert "shape_transformers_512: no stage config" in capsys.readouterr().err
    assert not out.exists()


def test_convert_keeps_layout_and_loads_identically(
    dirs: tuple[Path, Path, Path, Path], tmp_path: Path
) -> None:
    model_dir = dirs[0]
    assert main(["convert", str(model_dir), str(tmp_path / "out"), "--source", "t@1"]) == 0
    for stage in STAGES:
        name = f"shape_transformers_{stage}"
        got = mx.load(str(tmp_path / "out" / name / "model.safetensors"), return_metadata=True)
        tensors, meta = got  # type: ignore[misc]
        assert meta == {"format": "mlx", "source": "t@1"}
        assert all(v.dtype == mx.float16 for v in tensors.values())
        a = load_denoiser(model_dir / name, dtype=mx.float16).parameters()
        b = load_denoiser(tmp_path / "out" / name, dtype=mx.float16).parameters()
        for (ka, va), (kb, vb) in zip(tree_flatten(a), tree_flatten(b), strict=True):
            assert ka == kb and mx.array_equal(va, vb).item()
        cfg = (tmp_path / "out" / name / "config.json").read_text()
        assert cfg == (model_dir / name / "config.json").read_text()


def test_convert_rejects_a_dir_without_stages(tmp_path: Path) -> None:
    assert main(["convert", str(tmp_path), str(tmp_path / "out")]) == 1


def test_denoiser_files_only_fetches_requested_stages() -> None:
    assert denoiser_files((512, 1024)) == (
        "config.json", "model_index.json", "shape_transformers_512/*", "shape_transformers_1024/*",
    )  # fmt: skip


def _tiny_vecshape(tmp_path: Path) -> tuple[Path, Path]:
    """A VecShape and a DINOv2 snapshot dir with tiny random weights."""
    mx.random.seed(3)
    dit_cfg = VecSetDiTConfig(latent_dim=8, width=32, context_width=16, heads=2, depth=3,
                              mlp_ratio=2)  # fmt: skip
    vae_arch = dict(latent_dim=8, width=32, heads=2, depth=1, mlp_ratio=2, num_frequencies=2)
    for sub, model, config in (
        ("dit", VecSetDiT(dit_cfg), asdict(dit_cfg)),
        ("vae_decoder", ShapeVAEDecoder(ShapeDecoderConfig(**vae_arch)), {  # type: ignore[arg-type]
            "architecture": vae_arch, "latent_scale": 0.5, "latent_shift": 0.0,
            "mesh": {"bounds": 1.01, "iso_level": 0.0},
        }),
    ):  # fmt: skip
        (tmp_path / "vs" / sub).mkdir(parents=True)
        (tmp_path / "vs" / sub / "config.json").write_text(json.dumps(config))
        _save(model, tmp_path / "vs" / sub / "model.safetensors")
    index = {"dit": "dit", "vae_decoder": "vae_decoder",
             "conditioning": {"model": "x", "image_size": 28},
             "sampling": {"num_latents": 6, "steps": 3, "guidance_scale": 2.0,
                          "training_timesteps": 1000}}  # fmt: skip
    (tmp_path / "vs" / "model_index.json").write_text(json.dumps(index))
    dino = {"hidden_size": 16, "num_attention_heads": 2, "num_hidden_layers": 2, "patch_size": 14,
            "image_size": 28, "layer_norm_eps": 1e-6, "mlp_ratio": 2, "qkv_bias": True}  # fmt: skip
    (tmp_path / "dino").mkdir()
    (tmp_path / "dino" / "config.json").write_text(json.dumps(dino))
    _save(DINOv2(Dinov2Config(**dino)), tmp_path / "dino" / "model.safetensors")
    return tmp_path / "vs", tmp_path / "dino"


def test_coarse_mesh_end_to_end_on_tiny_vecshape(tmp_path: Path) -> None:
    vs_dir, dino_dir = _tiny_vecshape(tmp_path)
    models = load_vecshape(vs_dir, dtype=mx.float16)
    assert models.dit.x_embedder.weight.dtype == mx.float16
    assert models.dit.layers[0].norm0.weight.dtype == mx.float32  # norms stay fp32 (autocast)
    rgba = np.zeros((40, 30, 4), np.uint8)
    rgba[5:35, 5:25] = 200
    seen: list[tuple[int, int]] = []
    try:
        result = coarse_mesh(rgba, models=models, encoder=load_dinov2(dino_dir),
                             seed=0, levels=1, on_step=lambda *a: seen.append(a))  # fmt: skip
    except EmptyVolumeError:
        pytest.skip("random field has no surface")  # the composition still ran end to end
    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert len(result.faces) and np.abs(result.vertices).max() <= 1.01 + 1e-6
    assert set(result.seconds) == {"encode", "sample", "field", "mc"}


def test_cli_coarse_writes_a_mesh(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vs_dir, dino_dir = _tiny_vecshape(tmp_path)
    rgba = np.zeros((40, 30, 4), np.uint8)
    rgba[5:35, 5:25] = 200
    Image.fromarray(rgba, "RGBA").save(tmp_path / "in.png")
    out = tmp_path / "coarse.obj"
    argv = ["coarse", str(tmp_path / "in.png"), "-o", str(out), "--dtype", "fp32", "--seed", "0",
            "--levels", "1", "--steps", "2", "--vecshape-dir", str(vs_dir),
            "--dinov2-dir", str(dino_dir)]  # fmt: skip
    code = main(argv)
    if code == 1 and "no surface" in capsys.readouterr().err:
        pytest.skip("random field has no surface")  # the CLI still ran end to end
    assert code == 0
    vertices, faces = read_mesh(out)
    assert len(faces) and np.abs(vertices).max() <= 1.01 + 1e-5


def test_cli_coarse_rejects_bad_steps(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["coarse", str(tmp_path / "in.png"), "-o", str(tmp_path / "o.obj"), "--steps", "0"])


def test_cli_photo_to_mesh_runs_vecshape_first(
    dirs: tuple[Path, Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir, encoder_dir, image, _ = dirs
    vs_dir, dino_dir = _tiny_vecshape(tmp_path)
    saved, out = tmp_path / "coarse.obj", tmp_path / "out.glb"
    argv = [str(image), "-o", str(out), "--save-coarse", str(saved), "--resolution", "512",
            "--dtype", "fp32", "--seed", "0", "--coarse-steps", "2", "--coarse-levels", "1",
            "--vecshape-dir", str(vs_dir), "--dinov2-dir", str(dino_dir),
            "--model-dir", str(model_dir), "--encoder-dir", str(encoder_dir)]  # fmt: skip
    assert main(argv) == 1
    err = capsys.readouterr().err
    if "no surface" in err:
        pytest.skip("random field has no surface")  # VecShape still ran before the refine
    assert "shape_transformers_512: no stage config" in err  # the refine started after VecShape
    vertices, faces = read_mesh(saved)
    assert len(faces) and np.abs(vertices).max() <= 1.01 + 1e-5
    assert not out.exists()


def test_cli_rejects_save_coarse_with_a_given_coarse(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main([str(tmp_path / "in.png"), "-o", str(tmp_path / "o.glb"), "--coarse",
              str(tmp_path / "c.obj"), "--save-coarse", str(tmp_path / "s.obj")])  # fmt: skip


def test_cli_help_lists_the_other_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "coarse" in out and "convert" in out
