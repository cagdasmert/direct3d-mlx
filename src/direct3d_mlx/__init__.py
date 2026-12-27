"""MLX port of Direct3D-V3 and its VecShape coarse-mesh stage.

Photo → mesh in Python (`rgba` is an `[H, W, 4]` uint8 cutout, model dirs are local snapshots)::

    from direct3d_mlx import coarse_mesh, generate, load_dinov2, load_image_encoder, load_vecshape

    coarse = coarse_mesh(rgba, models=load_vecshape(vecshape_dir),
                         encoder=load_dinov2(dinov2_dir), seed=0)
    mesh = generate(rgba, coarse.vertices, coarse.faces, model_dir=direct3d_dir,
                    encoder=load_image_encoder(dinov3_dir), stages=(512, 1024),
                    max_tokens=150_000, seed=0)
"""

from __future__ import annotations

from direct3d_mlx.errors import (
    Direct3DError,
    EmptyVolumeError,
    InputImageError,
    ModelDownloadError,
    NonFiniteError,
    TokenBudgetError,
    WeightMismatchError,
)
from direct3d_mlx.pipeline import (
    VecShapeModels,
    coarse_mesh,
    generate,
    load_denoiser,
    load_dinov2,
    load_image_encoder,
    load_vecshape,
    model_dtype,
)
from direct3d_mlx.types import (
    CoarseResult,
    DenoiserConfig,
    MeshResult,
    SamplingConfig,
    StageConfig,
    StageResult,
)

__all__ = [
    "CoarseResult",
    "DenoiserConfig",
    "Direct3DError",
    "EmptyVolumeError",
    "InputImageError",
    "MeshResult",
    "ModelDownloadError",
    "NonFiniteError",
    "SamplingConfig",
    "StageConfig",
    "StageResult",
    "TokenBudgetError",
    "VecShapeModels",
    "WeightMismatchError",
    "coarse_mesh",
    "generate",
    "load_denoiser",
    "load_dinov2",
    "load_image_encoder",
    "load_vecshape",
    "model_dtype",
]
