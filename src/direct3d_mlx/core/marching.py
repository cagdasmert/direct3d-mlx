"""Marching cubes on the sparse per-patch SDF, then hole filling. Port of upstream's
`sparse_mc_infer`, `surface_cells` and `get_mesh` (`direct3d/utils/sparse_mc.py`).

Depends on: numpy, the sibling core modules `holes` and `mc_cases` (the classic marching-cubes
case table upstream uses, copied from scikit-image); errors. Samples are keyed by their flat grid
index; a cell is meshed only if all eight corners were sampled and their signs differ. Shared
edges are deduplicated by sorting, so vertex and face order match upstream exactly.
"""

from __future__ import annotations

import logging

import numpy as np

from direct3d_mlx.core.holes import fill_holes
from direct3d_mlx.core.mc_cases import CASES
from direct3d_mlx.errors import Direct3DError, EmptyVolumeError

log = logging.getLogger(__name__)

_CHUNK = 131072
_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _case_table() -> np.ndarray:
    return np.array(CASES, dtype=np.int8)


def sparse_samples(
    sdf: np.ndarray, coords: np.ndarray, *, resolution: int, patch_size: int, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sorted flat grid keys of every in-grid sample, and `sdf - threshold` at each.

    `sdf` is `[T, patch**3]` (z-major inside a patch), `coords` `[T, 3]` patch indices.
    """
    p = patch_size
    origins = coords.astype(np.int64) * p
    i = np.arange(p**3)
    offsets = (i // p**2, i // p % p, i % p)
    strides = (resolution**2, resolution, 1)
    base = origins @ np.array(strides, dtype=np.int64)
    delta = offsets[0] * strides[0] + offsets[1] * strides[1] + offsets[2]
    keys: np.ndarray = base[:, None] + delta[None, :]
    valid = np.ones(keys.shape, dtype=bool)
    for axis, offset in enumerate(offsets):
        coord = origins[:, axis, None] + offset
        valid &= (coord >= 0) & (coord < resolution - 1)
    flat = keys[valid]
    order = np.argsort(flat, kind="stable")
    if not len(flat):
        raise EmptyVolumeError("no SDF samples fall inside the voxel grid")
    values = sdf.reshape(valid.shape)[valid][order].astype(np.float32) - np.float32(threshold)
    return flat[order], values


def surface_cells(
    keys: np.ndarray, sdf: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray]:
    """Corner sample indices `[C, 8]` (classic corner order) and case ids of crossing cells."""
    r = resolution
    offsets = np.array([0, 1, r + 1, r, r * r, r * r + 1, r * r + r + 1, r * r + r])
    bits = 2 ** np.arange(8)
    cells, cases = [], []
    for start in range(0, len(keys), _CHUNK):
        neighbors = keys[start : start + _CHUNK, None] + offsets
        index = np.minimum(np.searchsorted(keys, neighbors), len(keys) - 1)
        case = ((sdf[index] < 0) * bits).sum(1)
        active = (case != 0) & (case != 255) & (keys[index] == neighbors).all(1)
        cells.append(index[active])
        cases.append(case[active])
    return np.concatenate(cells), np.concatenate(cases)


def _lerp(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """`torch.lerp`: `a + w (b - a)` below 0.5, `b - (b - a)(1 - w)` from 0.5."""
    d = b - a
    out: np.ndarray = np.where(w < 0.5, a + w * d, b - d * (np.float32(1) - w))
    return out


def cells_to_mesh(
    keys: np.ndarray, sdf: np.ndarray, cells: np.ndarray, cases: np.ndarray, resolution: int
) -> tuple[np.ndarray, np.ndarray]:
    """Triangles of the crossing cells: float32 vertices in [-0.5, 0.5]³, int64 faces `[F, 3]`."""
    if not len(cells):
        raise EmptyVolumeError("no surface crosses the marching cubes threshold")
    rows = _case_table()[cases]
    owners, slots = np.nonzero(rows >= 0)
    ends = cells[owners[:, None], np.array(_EDGES)[rows[owners, slots]]]
    n = len(keys)
    pair = ends.min(1) * n + ends.max(1)
    unique, faces = np.unique(pair, return_inverse=True)
    a, b = unique // n, unique % n

    def positions(idx: np.ndarray) -> np.ndarray:
        k = keys[idx]
        r = resolution
        return np.stack((k // r**2, k // r % r, k % r), 1).astype(np.float32)

    t = (sdf[a] / (sdf[a] - sdf[b]))[:, None]
    vertices = _lerp(positions(a), positions(b), t)
    return vertices / np.float32(resolution - 1) - np.float32(0.5), faces.reshape(-1, 3)


MAX_HOLE_EDGE = 0.30
"""Upstream's limit for filled holes, in units of the mesh cube's side (since 2026-12-25)."""


def sparse_marching_cubes(
    sdf: np.ndarray,
    coords: np.ndarray,
    *,
    resolution: int,
    patch_size: int,
    threshold: float,
    max_hole_edge: float | None = MAX_HOLE_EDGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch SDF `[T, patch**3]` at patch coords `[T, 3]` → watertight-ish mesh.

    Holes that need an edge longer than `max_hole_edge` to close stay open; None closes all.
    Hole filling failures are logged and the unfilled mesh returned, as upstream does.
    """
    keys, values = sparse_samples(
        sdf, coords, resolution=resolution, patch_size=patch_size, threshold=threshold
    )
    cells, cases = surface_cells(keys, values, resolution)
    vertices, faces = cells_to_mesh(keys, values, cells, cases, resolution)
    try:
        faces = fill_holes(vertices, faces, max_edge_length=max_hole_edge)
    except (Direct3DError, RuntimeError, ValueError) as error:
        log.warning("hole filling failed: %s", error)
    return vertices, faces
