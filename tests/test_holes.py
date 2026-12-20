from __future__ import annotations

import numpy as np

from direct3d_mlx.core.holes import build_boundary_loops, fill_holes

# Unit cube, outward-facing triangles (two per side).
CUBE_V = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float32,
)
CUBE_F = np.array(
    [
        [0, 2, 1], [0, 3, 2],  # z=0
        [4, 5, 6], [4, 6, 7],  # z=1
        [0, 1, 5], [0, 5, 4],  # y=0
        [3, 7, 6], [3, 6, 2],  # y=1
        [0, 4, 7], [0, 7, 3],  # x=0
        [1, 2, 6], [1, 6, 5],  # x=1
    ]
)  # fmt: skip


def _edge_counts(faces: np.ndarray) -> np.ndarray:
    e = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, counts = np.unique(np.sort(e, 1), axis=0, return_counts=True)
    return counts


def test_closed_mesh_is_unchanged() -> None:
    out = fill_holes(CUBE_V, CUBE_F)
    assert np.array_equal(out, CUBE_F)


def test_missing_side_is_closed_watertight() -> None:
    holed = CUBE_F[2:]  # remove the z=0 side
    out = fill_holes(CUBE_V, holed)
    assert len(out) == len(CUBE_F)
    assert (_edge_counts(out) == 2).all()


def test_filled_triangles_keep_outward_orientation() -> None:
    out = fill_holes(CUBE_V, CUBE_F[2:])
    new = out[len(CUBE_F) - 2 :]
    a, b, c = (CUBE_V[new[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    assert (normals[:, 2] < 0).all()  # the z=0 side faces -z


def test_loop_walk_uses_sorted_start_and_closes() -> None:
    edges = np.array([[5, 6], [6, 7], [7, 5], [1, 2], [2, 3], [3, 1]], dtype=np.int32)
    assert build_boundary_loops(edges) == [[1, 2, 3], [5, 6, 7]]
