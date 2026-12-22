"""Settings and defaults. The only module that reads the environment. No business logic."""

from __future__ import annotations

import os
from dataclasses import dataclass

RESOLUTIONS: tuple[int, ...] = (512, 1024, 1536)
DINO_FEATURE_LAYERS: tuple[int, ...] = (4, 8, 16, 32)
UPSTREAM_MODEL_REPO = "wushuang98/Direct3D-V3"
DEFAULT_MODEL_REPO = UPSTREAM_MODEL_REPO
"""Upstream's fp32 weights, cast to `--dtype` while loading. DIRECT3D_MODEL may name any repo
with the same layout, e.g. one written by `direct3d_mlx convert` (half the download)."""
DEFAULT_IMAGE_ENCODER_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_VECSHAPE_REPO = "wushuang98/VecShape"
"""The coarse-mesh model; its fp32 weights are cast to fp16 while loading."""
DEFAULT_COARSE_ENCODER_REPO = "facebook/dinov2-large"


@dataclass(frozen=True, slots=True)
class Settings:
    """Run settings, built once in cli.py and passed down."""

    model_repo: str = DEFAULT_MODEL_REPO
    image_encoder_repo: str = DEFAULT_IMAGE_ENCODER_REPO
    vecshape_repo: str = DEFAULT_VECSHAPE_REPO
    coarse_encoder_repo: str = DEFAULT_COARSE_ENCODER_REPO
    resolution: int = 1024
    max_tokens: int = 150_000
    target_faces: int | None = 2_000_000
    seed: int = 2026

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            model_repo=os.environ.get("DIRECT3D_MODEL", DEFAULT_MODEL_REPO),
            image_encoder_repo=os.environ.get("DIRECT3D_IMAGE_ENCODER", DEFAULT_IMAGE_ENCODER_REPO),
            vecshape_repo=os.environ.get("DIRECT3D_VECSHAPE", DEFAULT_VECSHAPE_REPO),
            coarse_encoder_repo=os.environ.get(
                "DIRECT3D_COARSE_ENCODER", DEFAULT_COARSE_ENCODER_REPO
            ),
        )
