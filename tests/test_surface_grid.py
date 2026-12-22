"""Narrow-band lattice refinement and surface extraction on analytic fields."""

from __future__ import annotations

import numpy as np
import pytest

from direct3d_mlx.core.surface_grid import extract_surface, lattice_axis, sample_field
from direct3d_mlx.errors import EmptyVolumeError

RADIUS = 0.55


def sphere(points: np.ndarray) -> np.ndarray:
    """tanh of a scaled SDF, positive inside: the shape of VecShape's field after tanh."""
    return np.tanh(8.0 * (RADIUS - np.linalg.norm(points, axis=-1))).astype(np.float32)


def _dense(field, points: int, bounds: float = 1.0) -> np.ndarray:  # type: ignore[no-untyped-def]
    axis = lattice_axis(points, bounds)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    return field(grid.reshape(-1, 3)).reshape((points,) * 3)


def test_refined_lattice_equals_dense_near_the_surface() -> None:
    counts: list[tuple[int, int, int]] = []
    got = sample_field(sphere, bounds=1.0, coarse_points=17, levels=2, band=0.9, batch=999,
                       on_level=lambda *a: counts.append(a))  # fmt: skip
    want = _dense(sphere, 65)
    assert got.shape == want.shape == (65, 65, 65)
    near = np.abs(want) < 0.9
    np.testing.assert_array_equal(got[near], want[near])
    assert np.array_equal(np.sign(got), np.sign(want))
    assert [c[:2] for c in counts] == [(0, 17), (1, 33), (2, 65)]
    assert sum(c[2] for c in counts) < 0.6 * 65**3


def test_extract_surface_is_the_sphere_with_outward_normals() -> None:
    values = sample_field(sphere, bounds=1.0, coarse_points=17, levels=2)
    for sign in (1, -1):  # either sign convention gives outward normals
        vertices, faces = extract_surface(sign * values, bounds=1.0)
        radius = np.linalg.norm(vertices, axis=1)
        assert np.abs(radius - RADIUS).max() < 2.0 / 64
        tri = vertices[faces].astype(np.float64)
        volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6
        assert volume == pytest.approx(4 / 3 * np.pi * RADIUS**3, rel=0.03)


def test_a_field_without_a_surface_raises() -> None:
    with pytest.raises(EmptyVolumeError):
        extract_surface(np.ones((5, 5, 5), np.float32), bounds=1.0)


def test_bad_arguments_raise() -> None:
    with pytest.raises(ValueError, match="coarse_points"):
        sample_field(sphere, bounds=1.0, coarse_points=1)
