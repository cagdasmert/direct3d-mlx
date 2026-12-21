"""Read coarse meshes and write results. Depends on: numpy, trimesh, pyfqmr; errors.
Ports upstream's `load_coarse` checks and `export_mesh` simplification (`direct3d/utils/mesh.py`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyfqmr
import trimesh

from direct3d_mlx.errors import Direct3DError

MESH_SUFFIXES = (".obj", ".glb", ".ply")


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """float32 vertices `[V, 3]` and int64 faces `[F, 3]` of an OBJ/GLB/PLY, unprocessed."""
    if path.suffix.lower() not in MESH_SUFFIXES:
        raise Direct3DError(f"{path}: choose a mesh in OBJ, GLB or PLY format")
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) or not len(mesh.vertices):
        raise Direct3DError(f"{path}: the mesh must contain triangles")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise Direct3DError(f"{path}: invalid vertices or face indices")
    return vertices, faces


def simplify(
    vertices: np.ndarray, faces: np.ndarray, target_faces: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """pyfqmr down to `target_faces` (aggressiveness 5, borders kept), as upstream exports."""
    if target_faces is None or len(faces) <= target_faces:
        return vertices, faces
    simplifier = pyfqmr.Simplify()
    simplifier.setMesh(vertices, faces)
    simplifier.simplify_mesh(
        target_count=target_faces, aggressiveness=5, preserve_border=True, verbose=False
    )
    v, f, _ = simplifier.getMesh()
    return np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.int64)


def write_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Export by suffix (GLB, OBJ, PLY, ...) without merging or reordering anything."""
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(path)
