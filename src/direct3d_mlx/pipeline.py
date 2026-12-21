"""Compose core models with checkpoint loading. No CLI, no argv, no exit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from direct3d_mlx.core.dinov3 import DINOv3
from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.core.image_prep import encoder_pixels
from direct3d_mlx.io.weights import check_one_to_one, read_safetensors
from direct3d_mlx.types import StageConfig, ViTConfig


def load_stage_config(stage_dir: Path) -> StageConfig:
    """Parse `shape_transformers_<res>/config.json`."""
    return StageConfig.from_dict(json.loads((stage_dir / "config.json").read_text()))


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
