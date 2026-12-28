"""Compose core models with checkpoint loading and run the cascade. No CLI, no argv, no exit."""

from __future__ import annotations

import gc
import json
import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from direct3d_mlx.core.autocast import linear_parameters
from direct3d_mlx.core.dinov2 import DINOv2, low_precision_parameters
from direct3d_mlx.core.dinov3 import DINOv3
from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.core.flow_sampler import sample_velocity
from direct3d_mlx.core.image_prep import encoder_pixels, vecshape_pixels
from direct3d_mlx.core.layers import TokenLayout, token_layout
from direct3d_mlx.core.marching import MAX_HOLE_EDGE, sparse_marching_cubes
from direct3d_mlx.core.sampler import mlx_noise, sample_x0
from direct3d_mlx.core.shape_decoder import ShapeVAEDecoder
from direct3d_mlx.core.surface_grid import extract_surface, sample_field
from direct3d_mlx.core.vecset_dit import VecSetDiT
from direct3d_mlx.core.voxelize import mesh_patches
from direct3d_mlx.errors import NonFiniteError, WeightMismatchError
from direct3d_mlx.io.weights import check_one_to_one, read_safetensors
from direct3d_mlx.types import (
    CoarseResult,
    Dinov2Config,
    FlowSamplingConfig,
    MeshResult,
    ShapeDecoderConfig,
    StageConfig,
    StageResult,
    VecSetDiTConfig,
    ViTConfig,
)

log = logging.getLogger(__name__)

NoiseFactory = Callable[[int, tuple[int, ...]], Iterator[mx.array]]
"""`(stage resolution, latent shape) -> draws`: initial latents, then one per sampling step."""


INFERENCE_DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}


def model_dtype(model_dir: Path) -> mx.Dtype:
    """The precision a Direct3D-V3 snapshot asks for: `inference_dtype` in `model_index.json`.

    1.1 needs bfloat16 (it overflows fp16). 1.0 names none and runs in fp16, as upstream does.
    """
    path = model_dir / "model_index.json"
    name = json.loads(path.read_text()).get("inference_dtype") if path.exists() else None
    if name is None:
        return mx.float16
    if name not in INFERENCE_DTYPES:
        known = ", ".join(INFERENCE_DTYPES)
        raise WeightMismatchError(f"{path}: unknown inference_dtype {name!r} (known: {known})")
    return INFERENCE_DTYPES[name]


def load_stage_config(stage_dir: Path) -> StageConfig:
    """Parse `shape_transformers_<res>/config.json`."""
    path = stage_dir / "config.json"
    if not path.exists():
        raise WeightMismatchError(f"{stage_dir}: no stage config; is this a Direct3D-V3 snapshot?")
    return StageConfig.from_dict(json.loads(path.read_text()))


def load_denoiser(stage_dir: Path, *, dtype: mx.Dtype = mx.float16) -> SparseDiT:
    """Build one stage's SparseDiT and load its `model.safetensors`, every tensor one to one."""
    model = SparseDiT(load_stage_config(stage_dir).denoiser)
    _load_strict(model, stage_dir / "model.safetensors", dtype)
    return model


def load_image_encoder(model_dir: Path, *, dtype: mx.Dtype = mx.float16) -> DINOv3:
    """Build DINOv3 from a Hugging Face snapshot dir (`config.json`, `model.safetensors`)."""
    config = ViTConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    model = DINOv3(config)
    _load_strict(model, model_dir / "model.safetensors", dtype)
    return model


def encode_image(encoder: DINOv3, rgba: np.ndarray, image_size: int) -> mx.array:
    """RGBA cutout `[H, W, 4]` → image context `[1, tokens, 4 * hidden]` for one stage."""
    return encoder(mx.array(encoder_pixels(rgba, image_size)))


def _load_strict(model: nn.Module, path: Path, dtype: mx.Dtype) -> None:
    tensors = read_safetensors(path, dtype=dtype)
    params = cast("list[tuple[str, mx.array]]", tree_flatten(model.parameters()))
    check_one_to_one({k: tuple(v.shape) for k, v in params}, tensors, source=str(path))
    model.load_weights(list(tensors.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())


def _load_autocast(model: nn.Module, path: Path, dtype: mx.Dtype, low: set[str]) -> None:
    """Load every tensor one to one; `low` names take `dtype`, the rest stay float32 (autocast)."""
    tensors = read_safetensors(path)
    params = cast("list[tuple[str, mx.array]]", tree_flatten(model.parameters()))
    check_one_to_one({k: tuple(v.shape) for k, v in params}, tensors, source=str(path))
    weights = []
    for k in list(tensors):  # cast one tensor at a time: never hold the whole fp32 file
        weights.append((k, tensors.pop(k).astype(dtype if k in low else mx.float32)))
        mx.eval(weights[-1][1])
    model.load_weights(weights, strict=True)
    model.eval()


def load_dinov2(model_dir: Path, *, dtype: mx.Dtype = mx.float16) -> DINOv2:
    """DINOv2 from a Hugging Face snapshot dir; matmul weights in `dtype`, the rest float32."""
    model = DINOv2(Dinov2Config.from_dict(json.loads((model_dir / "config.json").read_text())))
    _load_autocast(model, model_dir / "model.safetensors", dtype, low_precision_parameters(model))
    return model


@dataclass(frozen=True)
class VecShapeModels:
    """VecShape's DiT and VAE decoder with the settings from its `model_index.json`."""

    dit: VecSetDiT
    decoder: ShapeVAEDecoder
    sampling: FlowSamplingConfig
    image_size: int
    latent_scale: float
    latent_shift: float
    mesh: dict[str, Any]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise WeightMismatchError(f"{path}: missing; is this a VecShape snapshot?")
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def load_shape_decoder(model_dir: Path, *, dtype: mx.Dtype = mx.float16) -> ShapeVAEDecoder:
    """VecShape's VAE decoder alone, from the snapshot dir (Linear weights in `dtype`)."""
    index = _read_json(model_dir / "model_index.json")
    vae_dir = model_dir / index["vae_decoder"]
    vae = _read_json(vae_dir / "config.json")
    decoder = ShapeVAEDecoder(ShapeDecoderConfig(**vae["architecture"]))
    _load_autocast(decoder, vae_dir / "model.safetensors", dtype, linear_parameters(decoder))
    return decoder


def load_vecshape(model_dir: Path, *, dtype: mx.Dtype = mx.float16) -> VecShapeModels:
    """Build VecShape from a snapshot dir (`model_index.json`, `dit/`, `vae_decoder/`).

    As upstream runs it: Linear weights in `dtype` (float16 under its autocast), norms and
    everything else float32.
    """
    index = _read_json(model_dir / "model_index.json")
    dit_dir, vae_dir = model_dir / index["dit"], model_dir / index["vae_decoder"]
    dit = VecSetDiT(VecSetDiTConfig(**_read_json(dit_dir / "config.json")))
    _load_autocast(dit, dit_dir / "model.safetensors", dtype, linear_parameters(dit))
    vae = _read_json(vae_dir / "config.json")
    return VecShapeModels(
        dit=dit,
        decoder=load_shape_decoder(model_dir, dtype=dtype),
        sampling=FlowSamplingConfig(**index["sampling"]),
        image_size=int(index["conditioning"]["image_size"]),
        latent_scale=float(vae["latent_scale"]),
        latent_shift=float(vae["latent_shift"]),
        mesh=dict(vae["mesh"]),
    )


def coarse_mesh(
    rgba: np.ndarray,
    *,
    models: VecShapeModels,
    encoder: DINOv2,
    seed: int,
    latents: mx.array | None = None,
    steps: int | None = None,
    levels: int = 3,
    on_step: Callable[[int, int], None] | None = None,
) -> CoarseResult:
    """RGBA cutout → VecShape coarse mesh in `[-bounds, bounds]³` (before simplification).

    `latents` (float32 `[1, num_latents, latent_dim]`) replaces the seeded MLX draw, e.g. to
    replay upstream's torch noise. The field is sampled on a 65³ lattice refined `levels` times
    near the surface (3 gives 513³). `on_step(done, total)` reports sampling progress.
    """
    seconds: dict[str, float] = {}
    t0 = time.perf_counter()
    context = encoder(mx.array(vecshape_pixels(rgba, image_size=models.image_size)))
    mx.eval(context)
    seconds["encode"] = time.perf_counter() - t0

    sampling = models.sampling
    if latents is None:
        shape = (1, sampling.num_latents, models.dit.config.latent_dim)
        latents = mx.random.normal(shape, dtype=mx.float32, key=mx.random.key(seed))
    t0 = time.perf_counter()
    latents = sample_velocity(
        models.dit,
        latents,
        context,
        steps=steps or sampling.steps,
        guidance_scale=sampling.guidance_scale,
        training_timesteps=sampling.training_timesteps,
        on_step=on_step,
    )
    seconds["sample"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    features = models.decoder((1.0 / models.latent_scale) * latents + models.latent_shift)
    keys = models.decoder.field.keys(features)
    mx.eval(keys)

    def field(points: np.ndarray) -> np.ndarray:
        values = models.decoder.field(mx.array(points)[None], keys)
        return np.array(mx.tanh(values[0].astype(mx.float32)))

    bounds = float(models.mesh["bounds"])
    evaluated: list[int] = []
    grid = sample_field(
        field, bounds=bounds, levels=levels, on_level=lambda _l, _n, k: evaluated.append(k)
    )
    seconds["field"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    vertices, faces = extract_surface(grid, bounds=bounds, level=float(models.mesh["iso_level"]))
    seconds["mc"] = time.perf_counter() - t0
    log.info("coarse: %d field queries, %d faces", sum(evaluated), len(faces))
    return CoarseResult(vertices=vertices, faces=faces, queries=sum(evaluated), seconds=seconds)


def generate(
    rgba: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    model_dir: Path,
    encoder: DINOv3,
    stages: tuple[int, ...],
    max_tokens: int,
    seed: int,
    dtype: mx.Dtype | None = None,
    max_hole_edge: float | None = MAX_HOLE_EDGE,
    noise: NoiseFactory | None = None,
    on_step: Callable[[int, int, int], None] | None = None,
) -> MeshResult:
    """Refine a coarse mesh with the image, stage by stage (e.g. `(512, 1024)`).

    Each stage voxelises the previous stage's mesh, so only the coarse mesh's orientation has
    to match the image. One denoiser is resident at a time, in `dtype` (default: the precision the
    snapshot asks for, see `model_dtype`). `noise` defaults to MLX draws seeded
    with `seed + stage` (not the torch stream); `on_step(stage, step, steps)` reports progress.
    Holes needing an edge over `max_hole_edge` (the mesh cube has side 1) stay open; None fills all.
    """
    dtype = dtype or model_dtype(model_dir)
    results: list[StageResult] = []
    for stage in stages:
        stage_dir = model_dir / f"shape_transformers_{stage}"
        config = load_stage_config(stage_dir)
        cfg = config.denoiser
        seconds: dict[str, float] = {}

        t0 = time.perf_counter()
        patches = mesh_patches(
            vertices, faces, resolution=stage, patch_size=cfg.patch_size, max_tokens=max_tokens
        )
        coords = np.concatenate([np.zeros((len(patches), 1), np.int64), patches], axis=1)
        layout = token_layout(
            coords,
            head_dim=cfg.head_dim,
            window_size=cfg.window_size,
            shift_window=cfg.shift_window,
        )
        seconds["voxelize"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        context = encode_image(encoder, rgba, config.image_size)
        mx.eval(context)
        seconds["encode"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        model = load_denoiser(stage_dir, dtype=dtype)
        seconds["load"] = time.perf_counter() - t0
        shape = (len(coords), cfg.patch_size**3 * cfg.in_channels)
        draws = noise(stage, shape) if noise is not None else mlx_noise(shape, seed=seed + stage)
        log.info("stage %d: %d tokens", stage, len(coords))

        def progress(step: int, steps: int, stage: int = stage) -> None:
            if on_step is not None:
                on_step(stage, step, steps)

        def denoise(
            x: mx.array, t: mx.array, c: mx.array, m: SparseDiT = model, lay: TokenLayout = layout
        ) -> mx.array:
            return m(x, t, c, lay)

        t0 = time.perf_counter()
        try:
            sdf = sample_x0(
                denoise,
                context,
                draws,
                sampling=config.sampling,
                on_step=progress,
            )
        except NonFiniteError as error:
            hint = "; the model overflows fp16, use bf16 or fp32" if dtype == mx.float16 else ""
            name = str(dtype).removeprefix("mlx.core.")
            raise NonFiniteError(f"stage {stage}: {error} in {name}{hint}") from error
        sdf_np = np.array(sdf, dtype=np.float32)
        seconds["sample"] = time.perf_counter() - t0
        del model, denoise, sdf, context
        gc.collect()
        mx.clear_cache()

        t0 = time.perf_counter()
        vertices, faces = sparse_marching_cubes(
            sdf_np,
            patches,
            resolution=stage,
            patch_size=cfg.patch_size,
            threshold=config.mc_threshold,
            max_hole_edge=max_hole_edge,
        )
        seconds["mc"] = time.perf_counter() - t0
        results.append(StageResult(stage, len(coords), vertices, faces, seconds))
    return MeshResult(vertices=vertices, faces=faces, stages=tuple(results))
