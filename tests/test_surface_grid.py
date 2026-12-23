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


def test_follows_a_spike_too_thin_for_the_coarse_lattice() -> None:
    def spiked(points: np.ndarray) -> np.ndarray:
        """A sphere with a thin spike up +y to 0.9, between the coarse lattice lines. The field
        saturates within 0.02 of the surface, so coarse points near the spike do not notice it."""
        p = points.astype(np.float64)
        sphere = 0.4 - np.linalg.norm(p, axis=1)
        axis_point = np.stack(
            [np.full(len(p), 0.06), np.clip(p[:, 1], 0, 0.87), np.full(len(p), 0.06)], 1
        )
        spike = 0.03 - np.linalg.norm(p - axis_point, axis=1)
        return np.tanh(np.maximum(sphere, spike) / 0.01).astype(np.float32)

    values = sample_field(spiked, bounds=1.0, coarse_points=17, levels=3)
    exact = _dense(spiked, values.shape[0])

    assert extract_surface(values, bounds=1.0)[0][:, 1].max() > 0.88
    np.testing.assert_array_equal(values > 0, exact > 0)
