"""Close boundary loops of a marching-cubes mesh. Port of Direct3D-V3's hole filling.

Depends on: numpy. Ports three upstream pieces:
- `fill_holes_torch` (`direct3d/utils/fill_holes.py`): pick boundary edges, drop bad faces;
- `build_boundary_loops1` (`fillhole.cpp`): walk directed boundary edges into loops;
- `ear_clipping_batch_kernel` (`fillhole_kernel.cu`): triangulate each loop greedily by turning
  angle, penalising diagonals that already exist as mesh edges, and leaving a loop open when it
  cannot be closed with edges up to a given length.
"""

from __future__ import annotations

import math

import numpy as np

_F32 = np.float32


def build_boundary_loops(boundary_edges: np.ndarray) -> list[list[int]]:
    """Walk directed edges `(K, 2)` into closed loops of at least 3 vertices.

    Mirrors the C++ exactly, including iteration in ascending start-vertex order (`std::map`) and
    the `edge_stat % 2` choice at branching vertices. The C++ `edge_map[curr]` also inserts empty
    entries for dead-end vertices; those can never start a loop, so skipping them changes nothing.
    """
    edge_map: dict[int, list[int]] = {}
    edge_stat: dict[int, int] = {}
    for v0, v1 in boundary_edges.tolist():
        edge_map.setdefault(v0, []).append(v1)
        edge_stat[v0] = 0
        edge_stat[v1] = 0

    visited: set[int] = set()
    loops: list[list[int]] = []
    for start in sorted(edge_map):
        if start in visited:
            continue
        loop = [start]
        temp_visited = {start}
        curr, prev = start, -1
        visited.add(curr)
        next_v = -1
        while True:
            neighbors = edge_map.get(curr, [])
            if not neighbors:
                break
            if len(neighbors) == 1 or prev == -1:
                next_v = neighbors[0]
            else:
                next_v = neighbors[edge_stat.get(curr, 0) % 2]
            if next_v == -1 or next_v in temp_visited:
                break
            loop.append(next_v)
            temp_visited.add(next_v)
            prev, curr = curr, next_v
        if next_v != loop[0]:
            edge_stat[next_v] = edge_stat.get(next_v, 0) + 1
            continue
        if len(loop) >= 3:
            for v in loop:
                edge_stat[v] = edge_stat.get(v, 0) + 1
                visited.add(v)
            loops.append(loop)
    return loops


def _loop_normal(points: np.ndarray) -> np.ndarray:
    nxt = np.roll(points, -1, axis=0)
    total = np.zeros(3, dtype=_F32)
    for a, b in zip(points, nxt, strict=True):
        total += np.array(
            (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]),
            dtype=_F32,
        )
    length = _F32(math.sqrt(float(total @ total))) + _F32(1e-12)
    return (total / length).astype(_F32)


def _angle_scores(
    prev: np.ndarray, curr: np.ndarray, nxt: np.ndarray, normal: np.ndarray
) -> np.ndarray:
    v1 = curr - prev
    v2 = nxt - curr
    len1 = np.sqrt((v1 * v1).sum(1)) + _F32(1e-8)
    len2 = np.sqrt((v2 * v2).sum(1)) + _F32(1e-8)
    cos = np.clip(-(v1 * v2).sum(1) / (len1 * len2), -1.0, 1.0).astype(_F32)
    theta = np.arccos(cos)
    cross = np.cross(v1, v2)
    reflex = (cross @ normal) < 0
    out: np.ndarray = np.where(reflex, _F32(2 * math.pi) - theta, theta).astype(_F32)
    return out


def _within(a: np.ndarray, b: np.ndarray, limit: float) -> np.ndarray:
    """Which segments `a[i]`-`b[i]` are at most `limit` long (float64, as the kernel)."""
    d = a.astype(np.float64) - b
    out: np.ndarray = (d * d).sum(1) <= limit * limit
    return out


def triangulate_loops(
    loops: list[list[int]],
    vertices: np.ndarray,
    mesh_edges: np.ndarray,
    *,
    max_edge_length: float | None = None,
) -> np.ndarray:
    """Ear-clip each loop. `mesh_edges` `(E, 2)` are existing undirected edges (diagonal penalty).

    With `max_edge_length` (in vertex units), diagonals over it are never cut, and a loop with a
    longer rim edge, or with no diagonal left to cut, gets no faces at all.

    Returns:
        `(T, 3)` int32 new faces, loops in order, `len(loop) - 2` faces for each closed loop.
    """
    existing = {(min(a, b), max(a, b)) for a, b in mesh_edges.tolist()}
    verts = vertices.astype(_F32)
    out: list[tuple[int, int, int]] = []
    for loop in loops:
        ring = list(loop)
        rim = verts[ring]
        if max_edge_length is not None and not (
            _within(rim, np.roll(rim, -1, axis=0), max_edge_length).all()
        ):
            continue
        filled: list[tuple[int, int, int]] = []
        normal = _loop_normal(rim)
        while len(ring) > 2:
            idx = np.asarray(ring)
            prev_i, next_i = np.roll(idx, 1), np.roll(idx, -1)
            scores = _angle_scores(verts[prev_i], verts[idx], verts[next_i], normal)
            penalty = np.fromiter(
                ((min(a, b), max(a, b)) in existing for a, b in zip(prev_i, next_i, strict=True)),
                dtype=bool,
                count=len(idx),
            )
            scores = scores + np.where(penalty, _F32(10.0), _F32(0.0))
            if max_edge_length is not None:
                allowed = _within(verts[prev_i], verts[next_i], max_edge_length)
                if not allowed.any():
                    break
                scores = np.where(allowed, scores, _F32(np.inf))
            best = int(np.argmin(scores))  # first minimum, like the kernel's strict `<`
            filled.append((int(prev_i[best]), int(idx[best]), int(next_i[best])))
            del ring[best]
        else:
            out.extend(filled)
    return np.asarray(out, dtype=np.int32).reshape(-1, 3)


def _group_edges(
    faces: np.ndarray, num_vertices: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    keys = edges.min(1) * num_vertices + edges.max(1)
    unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
    return edges, unique, counts, first


def fill_holes(
    vertices: np.ndarray, faces: np.ndarray, *, max_edge_length: float | None = None
) -> np.ndarray:
    """Port of upstream `fill_holes_torch`: return faces with bad faces dropped and holes closed.

    Args:
        vertices: `(N, 3)` float.
        faces: `(M, 3)` integer.
        max_edge_length: leave a hole open if closing it needs a longer edge (vertex units).

    Returns:
        `(M', 3)` int64 faces.
    """
    faces = faces.astype(np.int64)
    num_vertices = len(vertices)
    edges, unique, counts, first = _group_edges(faces, num_vertices)
    face_ids = first[counts == 1] % len(faces)
    ids, number = np.unique(face_ids, return_counts=True)
    keep = np.ones(len(faces), dtype=bool)
    keep[ids[number == 2]] = False
    keep[first[counts > 2] % len(faces)] = False
    if not keep.all():
        faces = faces[keep]
        if not len(faces):
            return faces
        edges, unique, counts, first = _group_edges(faces, num_vertices)

    boundary = first[counts == 1]
    if not len(boundary):
        return faces
    _, inverse, per_face = np.unique(boundary % len(faces), return_inverse=True, return_counts=True)
    boundary_edges = edges[boundary[per_face[inverse] < 3]][:, [1, 0]]
    if not len(boundary_edges):
        return faces
    mesh_edges = np.stack((unique // num_vertices, unique % num_vertices), axis=1)
    loops = build_boundary_loops(boundary_edges)
    filled = triangulate_loops(
        loops, np.asarray(vertices), mesh_edges, max_edge_length=max_edge_length
    )
    return np.concatenate((faces, filled.astype(np.int64))) if len(filled) else faces
