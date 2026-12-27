"""The parity runner's point-to-triangle distance against a brute-force reference."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference"))

from parity_run import closest_on_triangles, compare, point_to_mesh  # noqa: E402


def _brute(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Min distance over a dense barycentric grid on each triangle (approximate from above)."""
    g = np.linspace(0, 1, 201)
    u, w = np.meshgrid(g, g)
    keep = u + w <= 1
    u, w = u[keep], w[keep]
    pts = a[:, None] + u[:, None] * (b - a)[:, None] + w[:, None] * (c - a)[:, None]
    return np.linalg.norm(pts - p[:, None], axis=-1).min(1)


def test_closest_point_matches_dense_search() -> None:
    rng = np.random.default_rng(0)
    a, b, c, p = (rng.normal(size=(300, 3)) for _ in range(4))
    got = np.linalg.norm(closest_on_triangles(p, a, b, c) - p, axis=-1)
    want = _brute(p, a, b, c)
    assert (got <= want + 1e-12).all()  # exact closest point is never farther than any sample
    np.testing.assert_allclose(got, want, atol=0.02)


def test_degenerate_triangles_use_nearest_corner() -> None:
    p = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 0.0]])[:, None]  # broadcast over 2 candidates
    a = np.zeros((2, 2, 3))
    b = np.zeros((2, 2, 3))
    c = np.zeros((2, 2, 3))
    c[:, 1] = [1.0, 0.0, 0.0]  # candidate 0 is a point, candidate 1 a segment
    out = closest_on_triangles(p, a, b, c)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.linalg.norm(out - p, axis=-1), [[1, 1], [2, 1]])


def test_identical_and_shifted_meshes() -> None:
    m = trimesh.creation.icosphere(subdivisions=4)
    v, f = m.vertices.astype(np.float32), m.faces
    pts = trimesh.sample.sample_surface(m, 2000, seed=0)[0]
    assert point_to_mesh(pts, v, f).max() < 1e-6
    assert compare(v, f, v.copy(), f.copy(), n=1000, tau=0.005)["chamfer_l1"] == 0.0
    shifted = compare(v * 1.01, f, v, f, n=20_000, tau=0.005)  # radius 1 -> 1.01
    assert abs(shifted["chamfer_l1"] - 0.01) < 1e-3
    assert shifted["f_score"] < 0.05


def test_point_to_mesh_measures_large_triangles_among_small_ones() -> None:
    """Hole filling adds triangles hundreds of times larger than the rest. Their centroids are
    far from most of their surface, so a nearest-centroid search alone misses them."""
    n = 60
    xy = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * 1e-3
    grid = np.concatenate([xy, np.full((len(xy), 1), 0.01)], axis=1)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    small = np.concatenate([np.stack([a, a + n, a + 1], 1), np.stack([a + 1, a + n, a + n + 1], 1)])
    big = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.3, 0.0]])
    vertices = np.concatenate([grid, big])
    faces = np.concatenate([small, [[len(grid), len(grid) + 1, len(grid) + 2]]])
    points = np.array([[0.02, 0.02, 0.0], [0.28, 0.01, 0.0], [0.03, 0.03, 0.002]])
    np.testing.assert_allclose(point_to_mesh(points, vertices, faces), [0.0, 0.0, 0.002], atol=1e-9)
