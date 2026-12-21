"""Compose core models with checkpoint loading. No CLI, no argv, no exit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import mlx.core as mx
from mlx.utils import tree_flatten

from direct3d_mlx.core.dit import SparseDiT
from direct3d_mlx.io.weights import check_one_to_one, read_safetensors
from direct3d_mlx.types import StageConfig


def load_stage_config(stage_dir: Path) -> StageConfig:
    """Parse `shape_transformers_<res>/config.json`."""
    return StageConfig.from_dict(json.loads((stage_dir / "config.json").read_text()))


def load_denoiser(stage_dir: Path, *, dtype: mx.Dtype = mx.float16) -> SparseDiT:
    """Build one stage's SparseDiT and load its `model.safetensors`, every tensor one to one."""
    model = SparseDiT(load_stage_config(stage_dir).denoiser)
    path = stage_dir / "model.safetensors"
    tensors = read_safetensors(path, dtype=dtype)
    params = cast("list[tuple[str, mx.array]]", tree_flatten(model.parameters()))
    expected = {k: tuple(v.shape) for k, v in params}
    check_one_to_one(expected, tensors, source=str(path))
    model.load_weights(list(tensors.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model
