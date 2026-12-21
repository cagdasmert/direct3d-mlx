"""Compose core models with checkpoint loading and run the cascade. No CLI, no argv, no exit."""

from __future__ import annotations

import gc
import json
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from direct3d_mlx.core.dinov3 import DINOv3
from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.core.image_prep import encoder_pixels
from direct3d_mlx.core.layers import TokenLayout, token_layout
from direct3d_mlx.core.marching import sparse_marching_cubes
from direct3d_mlx.core.sampler import mlx_noise, sample_x0
from direct3d_mlx.core.voxelize import mesh_patches
from direct3d_mlx.errors import WeightMismatchError
from direct3d_mlx.io.weights import check_one_to_one, read_safetensors
from direct3d_mlx.types import MeshResult, StageConfig, StageResult, ViTConfig

log = logging.getLogger(__name__)

NoiseFactory = Callable[[int, tuple[int, ...]], Iterator[mx.array]]
"""`(stage resolution, latent shape) -> draws`: initial latents, then one per sampling step."""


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
    dtype: mx.Dtype = mx.float16,
    noise: NoiseFactory | None = None,
    on_step: Callable[[int, int, int], None] | None = None,
) -> MeshResult:
    """Refine a coarse mesh with the image, stage by stage (e.g. `(512, 1024)`).

    Each stage voxelises the previous stage's mesh, so only the coarse mesh's orientation has
    to match the image. One denoiser is resident at a time. `noise` defaults to MLX draws seeded
    with `seed + stage` (not the torch stream); `on_step(stage, step, steps)` reports progress.
    """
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
        sdf = sample_x0(
            denoise,
            context,
            draws,
            sampling=config.sampling,
            on_step=progress,
        )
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
        )
        seconds["mc"] = time.perf_counter() - t0
        results.append(StageResult(stage, len(coords), vertices, faces, seconds))
    return MeshResult(vertices=vertices, faces=faces, stages=tuple(results))
