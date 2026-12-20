"""Stand-in for the `fillhole_cpp` extension, backed by `direct3d_mlx.core.holes` (numpy).

Mac-only reference: this is our port, not the original C++/CUDA (see docs/decisions.md D1).
"""

from __future__ import annotations

import torch

from direct3d_mlx.core.holes import build_boundary_loops, triangulate_loops


def fill_hole_cuda1(
    vertices: torch.Tensor,
    faces: torch.Tensor,  # noqa: ARG001 - the C++ signature takes it but never reads it
    boundary_edges: torch.Tensor,
    unique_edges: torch.Tensor,
) -> torch.Tensor:
    """Return new int32 faces `[T, 3]` closing the boundary loops (empty `[0, 3]` if none)."""
    loops = build_boundary_loops(boundary_edges.cpu().numpy())
    if not loops:
        return torch.empty((0, 3), dtype=torch.int32)
    tris = triangulate_loops(loops, vertices.cpu().float().numpy(), unique_edges.cpu().numpy())
    return torch.from_numpy(tris)
