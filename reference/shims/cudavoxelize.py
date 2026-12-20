"""Stand-in for the `cudavoxelize` extension, backed by `direct3d_mlx.core.voxelize` (numpy).

Mac-only reference: this is our port, not the original kernel (see docs/decisions.md D1).
"""

from __future__ import annotations

import torch

from direct3d_mlx.core.voxelize import voxelize_surface


def voxelize(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    voxel: torch.Tensor,
    num_faces: int,
    dim: int,
    threshold: float = 8.0,  # noqa: ARG001 - only widens the kernel's search, see core.voxelize
) -> None:
    """Fill the flat bool tensor `voxel` (`dim**3`) in place, like the CUDA kernel."""
    occupancy = voxelize_surface(
        vertices.detach().float().cpu().numpy(),
        faces[:num_faces].detach().cpu().numpy(),
        dim=dim,
    )
    voxel.copy_(torch.from_numpy(occupancy.reshape(-1)).to(voxel.device))
