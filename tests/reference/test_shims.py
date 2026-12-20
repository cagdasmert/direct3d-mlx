"""The Mac reference path: upstream code + shims, with a tiny random SparseDiT (no downloads).

Runs only when the `reference` dependency group (torch) is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

REF = Path(__file__).resolve().parents[2] / "reference"
sys.path[:0] = [str(REF / "shims"), str(REF / "upstream")]

import flash_attn  # noqa: E402
from direct3d.models.sparse_dit import SparseDiT  # noqa: E402
from direct3d.schedulers import sample_x0  # noqa: E402
from direct3d.utils.sparse_mc import sparse_mc_infer  # noqa: E402
from direct3d.utils.voxelization import mesh_patches as upstream_mesh_patches  # noqa: E402

from direct3d_mlx.core.voxelize import mesh_patches  # noqa: E402

TINY = dict(
    in_channels=1,
    hidden_size=64,
    context_dim=32,
    depth=3,
    num_heads=4,
    patch_size=8,
    decoder_hidden_size=4,
    num_decoder_blocks=1,
    window_size=4,
    shift_window=2,
    time_factor=1000,
    qk_norm=True,
    qkv_bias=False,
)


def _sphere() -> tuple[np.ndarray, np.ndarray]:
    m = trimesh.creation.icosphere(subdivisions=3)
    return m.vertices.astype(np.float32), m.faces


def test_varlen_shim_matches_dense_per_segment() -> None:
    g = torch.Generator().manual_seed(0)
    qkv = torch.randn(10, 3, 2, 16, generator=g)
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv, cu, 6)
    for a, b in ((0, 4), (4, 10)):
        q, k, v = qkv[a:b].unbind(1)
        w = torch.einsum("lhd,shd->hls", q, k).mul(16**-0.5).softmax(-1)
        want = torch.einsum("hls,shd->lhd", w, v)
        torch.testing.assert_close(out[a:b], want, rtol=1e-5, atol=1e-6)


def test_dense_shim_matches_einsum_cross_attention() -> None:
    g = torch.Generator().manual_seed(1)
    q = torch.randn(2, 5, 4, 8, generator=g)
    k = torch.randn(2, 7, 4, 8, generator=g)
    v = torch.randn(2, 7, 4, 8, generator=g)
    out = flash_attn.flash_attn_func(q, k, v)
    w = torch.einsum("blhd,bshd->bhls", q, k).mul(8**-0.5).softmax(-1)
    torch.testing.assert_close(out, torch.einsum("bhls,bshd->blhd", w, v), rtol=1e-5, atol=1e-6)


def test_patch_port_matches_upstream_torch() -> None:
    v, f = _sphere()
    want = upstream_mesh_patches(torch.from_numpy(v), torch.from_numpy(f).int(), 128, 8, 10_000)[
        :, 1:
    ].numpy()
    got = mesh_patches(v, f, resolution=128, patch_size=8, max_tokens=10_000)
    assert np.array_equal(got, want)


def test_upstream_denoiser_runs_through_shims() -> None:
    torch.manual_seed(0)
    model = SparseDiT(**TINY).eval()
    v, f = _sphere()
    coords = upstream_mesh_patches(torch.from_numpy(v), torch.from_numpy(f).int(), 64, 8, 10_000)
    cond = torch.randn(1, 7, TINY["context_dim"])
    gen = torch.Generator().manual_seed(1)
    sdf = sample_x0(
        model, coords.int(), cond, gen, patch_size=8, steps=2, guidance_scale=4.0,
        cfg_interval=(0.1, 0.9), resolution=64,
    )  # fmt: skip
    assert sdf.shape == (len(coords), 8**3)
    assert torch.isfinite(sdf).all()
    # Plant a sphere SDF to drive marching cubes + hole filling through the shims.
    idx = coords[:, 1:].long() * 8
    i = torch.arange(512)
    offs = torch.stack((i // 64, i // 8 % 8, i % 8), 1)
    pos = (idx[:, None] + offs) / 63 - 0.5
    planted = pos.norm(dim=-1) - 0.45
    verts, faces = sparse_mc_infer(planted, coords[:, 1:], 64, 8, mc_threshold=0.0)
    mesh = trimesh.Trimesh(verts.numpy(), faces.numpy(), process=False)
    assert len(faces) > 100
    assert abs(mesh.bounds[1] - 0.45).max() < 0.05
