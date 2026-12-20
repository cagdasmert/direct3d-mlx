"""Mesh → sparse surface patches. Port of Direct3D-V3's `cudavoxelize` kernel and `mesh_patches`.

Depends on: numpy. Arrays: float32 vertices `(N, 3)`, integer faces `(M, 3)`.

Grid convention (from `voxel_kernel.cu`): voxel `(i, j, k)` of a `dim`³ grid is the cube
starting at `idx / (dim - 1) - 0.5` with edge `1 / (dim - 1)`. A voxel is occupied when the cube
and a triangle overlap under the 13-axis separating-axis test (Akenine-Möller), touching included.

The CUDA kernel scans each triangle's voxel bbox widened by `int(threshold + 1) = 9` voxels. That
only widens the search: any cube two or more voxels outside the tight bbox is separated on a cube
axis by a full voxel width, far beyond float error. So a margin of 1 gives the same occupancy at a
fraction of the cost.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from direct3d_mlx.errors import EmptyVolumeError, TokenBudgetError

_F32 = np.float32
_CHUNK_CANDIDATES = 4_000_000


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out: np.ndarray = a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        ),
        axis=1,
    )


def _overlaps(tv: tuple[np.ndarray, ...], half: np.float32, axis: np.ndarray) -> np.ndarray:
    """Per-candidate: do triangle and cube projections overlap on `axis` `(K, 3)`?"""
    p0, p1, p2 = (_dot(v, axis) for v in tv)
    lo = np.minimum(p0, np.minimum(p1, p2))
    hi = np.maximum(p0, np.maximum(p1, p2))
    a = np.abs(axis)
    r = half * a[:, 0] + half * a[:, 1] + half * a[:, 2]
    zero = (axis[:, 0] == 0) & (axis[:, 1] == 0) & (axis[:, 2] == 0)
    out: np.ndarray = zero | ~((lo > r) | (hi < -r))
    return out


def _sat(tri: np.ndarray, corner: np.ndarray, half: np.float32) -> np.ndarray:
    """Triangle `(K, 3, 3)` vs cubes with min corner `(K, 3)` and half-edge `half` → bool `(K,)`."""
    center = corner + half
    tv = (tri[:, 0] - center, tri[:, 1] - center, tri[:, 2] - center)
    e0, e1, e2 = tv[1] - tv[0], tv[2] - tv[1], tv[0] - tv[2]
    zeros = np.zeros(len(center), dtype=_F32)
    ones = np.ones(len(center), dtype=_F32)
    axes = [
        np.stack((ones, zeros, zeros), 1),
        np.stack((zeros, ones, zeros), 1),
        np.stack((zeros, zeros, ones), 1),
        _cross(e0, e1),
    ]
    for e in (e0, e1, e2):
        axes.append(np.stack((zeros, -e[:, 2], e[:, 1]), 1))
    for e in (e0, e1, e2):
        axes.append(np.stack((e[:, 2], zeros, -e[:, 0]), 1))
    for e in (e0, e1, e2):
        axes.append(np.stack((-e[:, 1], e[:, 0], zeros), 1))
    keep = np.ones(len(center), dtype=bool)
    for axis in axes:
        keep &= _overlaps(tv, half, axis)
    return keep


def voxelize_surface(vertices: np.ndarray, faces: np.ndarray, *, dim: int) -> np.ndarray:
    """Occupancy of every voxel touched by a triangle.

    Args:
        vertices: `(N, 3)` float, already in the kernel's frame (the reference halves coordinates
            before calling the kernel; see `mesh_patches`).
        faces: `(M, 3)` integer vertex indices.
        dim: grid size per axis.

    Returns:
        `(dim, dim, dim)` bool, indexed `[i, j, k]`.
    """
    occupancy = np.zeros((dim, dim, dim), dtype=bool)
    tri = vertices.astype(_F32)[faces.astype(np.int64)]
    if not len(tri):
        return occupancy
    scale = dim - 1
    # The kernel computes `(min + 0.5) * (DIM-1)` in double before floorf.
    lo = np.floor((tri.min(axis=1).astype(np.float64) + 0.5) * scale).astype(np.int64)
    hi = np.floor((tri.max(axis=1).astype(np.float64) + 0.5) * scale).astype(np.int64)
    lo = np.clip(lo - 1, 0, dim - 1)
    hi = np.clip(hi + 1, 0, dim - 1)
    extent = np.maximum(hi - lo + 1, 0)
    counts = extent.prod(axis=1)
    half = _F32(0.5) / _F32(scale)

    start = 0
    while start < len(tri):
        stop = start + 1
        total = counts[start]
        while stop < len(tri) and total + counts[stop] <= _CHUNK_CANDIDATES:
            total += counts[stop]
            stop += 1
        part = slice(start, stop)
        owner = np.repeat(np.arange(start, stop), counts[part])
        offsets = np.concatenate(([0], np.cumsum(counts[part])[:-1]))
        local = np.arange(len(owner)) - np.repeat(offsets, counts[part])
        ny, nz = extent[owner, 1], extent[owner, 2]
        idx = np.stack(
            (
                lo[owner, 0] + local // (ny * nz),
                lo[owner, 1] + (local // nz) % ny,
                lo[owner, 2] + local % nz,
            ),
            axis=1,
        )
        # `(float)i/(DIM-1) - 0.5`: float division, double subtraction, stored as float.
        corner = ((idx.astype(_F32) / _F32(scale)).astype(np.float64) - 0.5).astype(_F32)
        hit = _sat(tri[owner], corner, half)
        hits = idx[hit]
        occupancy[hits[:, 0], hits[:, 1], hits[:, 2]] = True
        start = stop
    return occupancy


def surface_patches(occupancy: np.ndarray, *, patch_size: int) -> np.ndarray:
    """Patch coords touched by occupied voxels after a +1 dilation on each axis.

    Port of the patch-space accumulation in upstream `voxelize()`: every occupied voxel `p` marks
    the patches of `p` and `min(p + 1, dim - 1)` on each axis (8 combinations).

    Returns:
        `(K, 3)` int64 patch coords in lexicographic order (same as `torch.nonzero`).
    """
    dim = occupancy.shape[0]
    grid = dim // patch_size
    points = np.argwhere(occupancy)
    lo = points // patch_size
    hi = np.minimum(points + 1, dim - 1) // patch_size
    marked = np.zeros((grid, grid, grid), dtype=bool)
    for x, y, z in product((lo, hi), repeat=3):
        marked[x[:, 0], y[:, 1], z[:, 2]] = True
    return np.argwhere(marked)


def mesh_patches(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    resolution: int,
    patch_size: int,
    max_tokens: int,
) -> np.ndarray:
    """Normalise a coarse mesh and return its surface patch coords, shrinking it to fit the budget.

    Port of upstream `mesh_patches`: centre on the bbox, scale the longest side to 1.9, halve
    (inside `voxelize`), and shrink by 0.99 until at most `max_tokens` patches are occupied.

    Returns:
        `(K, 3)` int64 patch coords. Upstream prepends a zero batch column; callers add it.
    """
    v = vertices.astype(_F32)
    low, high = v.min(axis=0), v.max(axis=0)
    extent = (high - low).max()
    if extent <= 0:
        raise EmptyVolumeError("The coarse mesh has zero extent.")
    centered = (v - (low + high) / _F32(2)) * (_F32(1.9) / extent)
    scale = 1.0
    while True:
        scaled = (centered * _F32(scale)).astype(_F32) * _F32(0.5)
        occupancy = voxelize_surface(scaled, faces, dim=resolution)
        coords = surface_patches(occupancy, patch_size=patch_size)
        if not len(coords):
            raise EmptyVolumeError(f"No occupied patches at resolution {resolution}.")
        if len(coords) <= max_tokens:
            return coords
        if scale < 1 / (resolution - 1):
            raise TokenBudgetError(
                f"At resolution {resolution} the mesh needs at least {len(coords)} tokens."
            )
        scale *= 0.99
