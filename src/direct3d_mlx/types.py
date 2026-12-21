"""Shared types. Depends on: stdlib, numpy.

Field names mirror the upstream `shape_transformers_*/config.json` so a stage config
parses with `StageConfig.from_dict(json.loads(...))` and nothing is renamed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class DenoiserConfig:
    """Architecture of one SparseDiT stage (identical across 512/1024/1536 except windows)."""

    in_channels: int
    hidden_size: int
    context_dim: int
    depth: int
    num_heads: int
    patch_size: int
    decoder_hidden_size: int
    num_decoder_blocks: int
    qk_norm: bool
    qkv_bias: bool
    window_size: int
    shift_window: int
    time_factor: int
    cam_channels: int = 0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """x0-prediction sampler settings for one stage."""

    steps: int
    guidance_scale: float
    cfg_interval: tuple[float, float]
    clamp_range: tuple[float, float] = (-1.0, 1.0)


@dataclass(frozen=True, slots=True)
class StageConfig:
    """One cascade stage: grid resolution, conditioning image size, model and sampler."""

    resolution: int
    mc_threshold: float
    image_size: int
    denoiser: DenoiserConfig
    sampling: SamplingConfig

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageConfig:
        sampling = dict(data["sampling"])
        sampling["cfg_interval"] = tuple(sampling["cfg_interval"])
        if "clamp_range" in sampling:
            sampling["clamp_range"] = tuple(sampling["clamp_range"])
        return cls(
            resolution=int(data["resolution"]),
            mc_threshold=float(data["mc_threshold"]),
            image_size=int(data["image_size"]),
            denoiser=DenoiserConfig(**data["denoiser"]),
            sampling=SamplingConfig(**sampling),
        )


@dataclass(frozen=True, slots=True)
class ViTConfig:
    """The DINOv3 ViT fields this port uses; names match its `config.json`."""

    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    num_register_tokens: int
    patch_size: int
    layer_norm_eps: float
    rope_theta: float
    query_bias: bool
    key_bias: bool
    value_bias: bool
    proj_bias: bool
    mlp_bias: bool
    use_gated_mlp: bool
    hidden_act: str

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ViTConfig:
        """Pick the known fields from a Hugging Face config, ignoring the rest."""
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})


@dataclass(frozen=True, slots=True)
class StageResult:
    """One cascade stage's mesh (before simplification) and where its time went."""

    resolution: int
    tokens: int
    vertices: np.ndarray
    faces: np.ndarray
    seconds: dict[str, float]


@dataclass(frozen=True, slots=True)
class MeshResult:
    """The final mesh, in the [-0.5, 0.5]³ frame of the last stage, and every stage's result."""

    vertices: np.ndarray
    faces: np.ndarray
    stages: tuple[StageResult, ...]
