from __future__ import annotations

import numpy as np

from direct3d_mlx.core.voxelize import mesh_patches, surface_patches, voxelize_surface


def _brute_force(vertices: np.ndarray, faces: np.ndarray, dim: int) -> np.ndarray:
    """Independent float64 triangle/box SAT over every voxel (no bbox culling)."""
    h = 0.5 / (dim - 1)
    idx = np.stack(np.meshgrid(*(np.arange(dim),) * 3, indexing="ij"), -1).reshape(-1, 3)
    centers = idx / (dim - 1) - 0.5 + h
    out = np.zeros(len(idx), dtype=bool)
    for f in faces:
        tri = vertices[f].astype(np.float64)
        v = tri[None] - centers[:, None]  # (V, 3, 3)
        e = [v[:, 1] - v[:, 0], v[:, 2] - v[:, 1], v[:, 0] - v[:, 2]]
        axes = [np.broadcast_to(a, (len(idx), 3)) for a in np.eye(3)]
        axes.append(np.cross(e[0], e[1]))
        for unit in np.eye(3):
            axes += [np.cross(unit, ei) for ei in e]
        hit = np.ones(len(idx), dtype=bool)
        for a in axes:
            p = np.einsum("vkd,vd->vk", v, a)
            r = h * np.abs(a).sum(1)
            hit &= ~((p.min(1) > r + 1e-12) | (p.max(1) < -r - 1e-12))
        out |= hit
    return out.reshape(dim, dim, dim)


def test_voxelize_matches_brute_force_sat() -> None:
    rng = np.random.default_rng(0)
    vertices = (rng.random((12, 3)) - 0.5).astype(np.float32) * 0.9
    faces = rng.integers(0, 12, size=(8, 3))
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])]
    got = voxelize_surface(vertices, faces, dim=12)
    want = _brute_force(vertices, faces, 12)
    assert got.any()
    assert np.array_equal(got, want)


def test_surface_patches_dilates_by_one_voxel() -> None:
    occ = np.zeros((16, 16, 16), dtype=bool)
    occ[7, 3, 3] = True  # last voxel of patch 0 on x, so +1 spills into patch 1
    coords = surface_patches(occ, patch_size=8)
    assert coords.tolist() == [[0, 0, 0], [1, 0, 0]]


def test_mesh_patches_respects_token_budget() -> None:
    # unit tetrahedron
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    full = mesh_patches(v, f, resolution=64, patch_size=8, max_tokens=10_000)
    small = mesh_patches(v, f, resolution=64, patch_size=8, max_tokens=len(full) // 2)
    assert len(small) <= len(full) // 2 < len(full)
