"""Sample an implicit field on a fine cubic lattice by refining only near its zero level set,
then extract the surface. Written for this package (MIT); it does not derive from FlashVDM.

Depends on: numpy, scikit-image (`marching_cubes`). The field is any callable from points
`[P, 3]` to values `[P]` (negative outside, positive inside, or the reverse: the winding is
fixed afterwards). Level 0 evaluates every lattice point. Each refinement doubles the lattice
(`n → 2n - 1` points per axis, so old points stay on it). New points are evaluated only inside
"active" cells: cells whose corners change sign or come within `band` of zero, grown by
`margin` cells. Every other point takes the linear interpolation of its coarse neighbours, which
keeps the sign of regions far from the surface. A part thinner than the coarse spacing can leave
the active cells, so each level then follows the surface: any cell it crosses gets all its corners
evaluated, until no crossing is left at an unevaluated point. Parts that no lattice point notices
and that touch no visible surface are still missed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial

import numpy as np
from skimage.measure import marching_cubes

from direct3d_mlx.errors import EmptyVolumeError

log = logging.getLogger(__name__)

Field = Callable[[np.ndarray], np.ndarray]
"""float32 points `[P, 3]` → float32 values `[P]`."""

Index = tuple[np.ndarray, np.ndarray, np.ndarray]
"""Lattice indices of points, one array per axis."""


def lattice_axis(points: int, bounds: float) -> np.ndarray:
    """The float32 coordinates of `points` lattice points per axis spanning `[-bounds, bounds]`."""
    return np.linspace(-bounds, bounds, points, dtype=np.float64).astype(np.float32)


def _evaluate(field: Field, points: np.ndarray, batch: int) -> np.ndarray:
    out = np.empty(len(points), dtype=np.float32)
    for start in range(0, len(points), batch):
        out[start : start + batch] = field(points[start : start + batch])
    return out


def _upsample(values: np.ndarray) -> np.ndarray:
    """`[n, n, n]` → `[2n-1]³` by linear interpolation; even indices keep the old values."""
    out = values
    for axis in range(3):
        n = out.shape[axis]
        shape = list(out.shape)
        shape[axis] = 2 * n - 1
        fine = np.empty(shape, dtype=np.float32)
        even = [slice(None)] * 3
        odd = [slice(None)] * 3
        even[axis], odd[axis] = slice(0, None, 2), slice(1, None, 2)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, n - 1), slice(1, n)
        fine[tuple(even)] = out
        fine[tuple(odd)] = 0.5 * (out[tuple(lo)] + out[tuple(hi)])
        out = fine
    return out


def active_cells(values: np.ndarray, *, band: float, margin: int) -> np.ndarray:
    """Bool `[n-1]³`: cells whose 8 corners change sign or reach within `band` of zero,
    dilated by `margin` cells in every direction."""
    corners = [
        values[
            i : values.shape[0] - 1 + i, j : values.shape[1] - 1 + j, k : values.shape[2] - 1 + k
        ]
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
    ]
    low = np.minimum.reduce(corners)
    high = np.maximum.reduce(corners)
    near = np.minimum.reduce([np.abs(c) for c in corners]) < band
    active: np.ndarray = (low <= 0) & (high >= 0) | near
    for _ in range(margin):
        grown = active.copy()
        for axis in range(3):
            n = active.shape[axis]
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[axis], b[axis] = slice(0, n - 1), slice(1, n)
            grown[tuple(a)] |= active[tuple(b)]
            grown[tuple(b)] |= active[tuple(a)]
        active = grown
    return active


def _points_of_cells(cells: np.ndarray) -> np.ndarray:
    """Bool `[2n-1]³` fine-lattice points lying in (or on) the given coarse cells `[n-1]³`."""
    fine_cells = cells.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)
    side = fine_cells.shape[0] + 1
    mask = np.zeros((side, side, side), dtype=bool)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                mask[i : side - 1 + i, j : side - 1 + j, k : side - 1 + k] |= fine_cells
    return mask


def _open_corners(inside: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Bool mask of the unevaluated points on cells whose corners differ in sign."""
    n = inside.shape
    parts = [
        tuple(slice(o, size - 1 + o) for o, size in zip(offset, n, strict=True))
        for offset in np.ndindex(2, 2, 2)
    ]
    some = np.logical_or.reduce([inside[c] for c in parts])
    every = np.logical_and.reduce([inside[c] for c in parts])
    crossed = some & ~every
    corners = np.zeros(n, dtype=bool)
    for c in parts:
        corners[c] |= crossed
    found: np.ndarray = corners & ~known
    return found


def _follow_surface(
    values: np.ndarray, known: np.ndarray, evaluate: Callable[[Index], np.ndarray]
) -> int:
    """Evaluate, in place, every point the surface needs until all corners of every crossed cell
    are known. Returns how many points that took. After the first pass only the box around the
    points just evaluated can hold new crossings, so only it is searched."""
    box = tuple(slice(0, size) for size in values.shape)
    total = 0
    while True:
        found = np.nonzero(_open_corners(values[box] > 0, known[box]))
        if not len(found[0]):
            return total
        index = (found[0] + box[0].start, found[1] + box[1].start, found[2] + box[2].start)
        values[index] = evaluate(index)
        known[index] = True
        total += len(index[0])
        box = tuple(
            slice(max(0, int(i.min()) - 1), min(size, int(i.max()) + 2))
            for i, size in zip(index, values.shape, strict=True)
        )


def sample_field(
    field: Field,
    *,
    bounds: float,
    coarse_points: int = 65,
    levels: int = 3,
    band: float = 0.95,
    margin: int = 1,
    batch: int = 32_768,
    on_level: Callable[[int, int, int], None] | None = None,
) -> np.ndarray:
    """Field values on a `[(coarse_points - 1) * 2**levels + 1]³` lattice over `[-bounds, bounds]³`.

    `on_level(level, points_per_axis, evaluated)` reports each level. The finest level uses no
    margin: its cells are already the ones marching cubes will see.
    """
    if coarse_points < 2 or levels < 0 or batch < 1:
        raise ValueError("need coarse_points >= 2, levels >= 0 and batch >= 1")

    def at(index: Index, axis: np.ndarray) -> np.ndarray:
        points = np.stack([axis[index[0]], axis[index[1]], axis[index[2]]], axis=-1)
        return _evaluate(field, points, batch)

    axis = lattice_axis(coarse_points, bounds)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    values = _evaluate(field, grid, batch).reshape((coarse_points,) * 3)
    known = np.ones(values.shape, dtype=bool)
    if on_level is not None:
        on_level(0, coarse_points, values.size)
    for level in range(1, levels + 1):
        cells = active_cells(values, band=band, margin=0 if level == levels else margin)
        fine = _upsample(values)
        todo = _points_of_cells(cells)
        fine_known = np.zeros(fine.shape, dtype=bool)
        fine_known[::2, ::2, ::2] = known
        todo &= ~fine_known
        i, j, k = np.nonzero(todo)
        n = fine.shape[0]
        axis = lattice_axis(n, bounds)
        fine[i, j, k] = at((i, j, k), axis)
        fine_known |= todo
        followed = _follow_surface(fine, fine_known, partial(at, axis=axis))
        values, known = fine, fine_known
        if on_level is not None:
            on_level(level, n, len(i) + followed)
    return values


def extract_surface(
    values: np.ndarray, *, bounds: float, level: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Marching cubes on the lattice → float32 vertices in `[-bounds, bounds]³` and int64 faces,
    wound so the enclosed volume is positive (outward normals)."""
    if not (values.min() < level < values.max()):
        raise EmptyVolumeError("the field never crosses its level: no surface to extract")
    vertices, faces, _, _ = marching_cubes(values, level=level, method="lewiner")  # type: ignore[no-untyped-call]
    step = 2 * bounds / (values.shape[0] - 1)
    vertices = (vertices * step - bounds).astype(np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    tri = vertices[faces].astype(np.float64)
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
    if volume < 0:
        faces = faces[:, ::-1].copy()
    return vertices, faces
