from __future__ import annotations

import numpy as np
import pytest

from direct3d_mlx.core.holes import build_boundary_loops, fill_holes, triangulate_loops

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


@pytest.mark.parametrize("limit", [0.99, 1.0, 1.4])
def test_a_hole_that_needs_a_longer_edge_stays_open(limit: float) -> None:
    holed = CUBE_F[2:]  # rim edges are 1 long, either diagonal is sqrt(2)
    assert np.array_equal(fill_holes(CUBE_V, holed, max_edge_length=limit), holed)


def test_a_hole_within_the_limit_is_filled_as_without_one() -> None:
    holed = CUBE_F[2:]
    want = fill_holes(CUBE_V, holed)
    assert np.array_equal(fill_holes(CUBE_V, holed, max_edge_length=1.5), want)


def test_the_limit_applies_to_each_hole_on_its_own() -> None:
    v = np.concatenate((CUBE_V, CUBE_V * np.float32(0.1) + 5))
    f = np.concatenate((CUBE_F[2:], CUBE_F[2:] + 8))
    out = fill_holes(v, f, max_edge_length=0.5)
    assert len(out) == len(f) + 2
    assert (out[len(f) :] >= 8).all()  # only the small cube's hole


def test_an_edge_exactly_at_the_limit_is_allowed() -> None:
    v = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0.25, 0.25, 1]], dtype=np.float32)
    loop, none = [[0, 1, 2]], np.empty((0, 2), int)
    at = float(np.sqrt(0.5))  # the hypotenuse; its square rounds to just above 0.5
    assert len(triangulate_loops(loop, v, none, max_edge_length=at)) == 1
    assert len(triangulate_loops(loop, v, none, max_edge_length=at - 1e-6)) == 0


def test_the_limit_steers_the_fill_to_a_shorter_diagonal() -> None:
    # A rhombus: diagonal 1-3 is 1 long and 0-2 is 3. The short one is already a mesh edge, so
    # its penalty makes the unlimited fill take the long one.
    v = np.array([[-1.5, 0, 0], [0, -0.5, 0], [1.5, 0, 0], [0, 0.5, 0]], dtype=np.float32)
    loop, edges = [[0, 1, 2, 3]], np.array([[1, 3]])

    def shared(tris: np.ndarray) -> set[int]:
        return set(tris[0].tolist()) & set(tris[1].tolist())

    assert shared(triangulate_loops(loop, v, edges)) == {0, 2}
    assert shared(triangulate_loops(loop, v, edges, max_edge_length=2.0)) == {1, 3}


def test_a_partly_filled_hole_is_dropped_whole() -> None:
    # A 12-gon of radius 1: six cuts of length 1.0 fit the limit, then only 1.73 ones are left.
    a = np.arange(12) * np.pi / 6
    v = np.stack((np.cos(a), np.sin(a), 0 * a), 1).astype(np.float32)
    loop, none = [list(range(12))], np.empty((0, 2), int)
    assert len(triangulate_loops(loop, v, none)) == 10
    assert len(triangulate_loops(loop, v, none, max_edge_length=1.1)) == 0
