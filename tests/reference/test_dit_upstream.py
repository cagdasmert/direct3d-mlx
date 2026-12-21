"""MLX SparseDiT against the upstream torch SparseDiT, both with the same tiny random weights.

Runs only when the `reference` dependency group (torch) is installed. Needs no downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch")
trimesh = pytest.importorskip("trimesh")

REF = Path(__file__).resolve().parents[2] / "reference"
sys.path[:0] = [str(REF / "shims"), str(REF / "upstream")]

from direct3d.models import sparse_atten  # noqa: E402
from direct3d.models.sparse_dit import SparseDiT as TorchSparseDiT  # noqa: E402
from direct3d.utils.voxelization import mesh_patches  # noqa: E402

from direct3d_mlx.core.dit import SparseDiT  # noqa: E402
from direct3d_mlx.core.layers import token_layout  # noqa: E402
from direct3d_mlx.core.windows import window_partition  # noqa: E402
from direct3d_mlx.types import DenoiserConfig  # noqa: E402

TINY: dict[str, Any] = dict(
    in_channels=1,
    hidden_size=64,
    context_dim=32,
    depth=5,
    num_heads=4,
    patch_size=8,
    decoder_hidden_size=4,
    num_decoder_blocks=2,
    window_size=4,
    shift_window=2,
    time_factor=1000,
    qk_norm=True,
    qkv_bias=False,
)


def _coords() -> torch.Tensor:
    m = trimesh.creation.icosphere(subdivisions=3)
    v = torch.from_numpy(m.vertices.astype(np.float32))
    return mesh_patches(v, torch.from_numpy(m.faces).int(), 64, 8, 10_000).int()


def _models() -> tuple[Any, SparseDiT]:
    torch.manual_seed(0)
    ref = TorchSparseDiT(**TINY).eval()
    with torch.no_grad():  # move norms off their identity init so they are tested too
        for name, p in ref.named_parameters():
            if "norm" in name:
                p.add_(0.3 * torch.randn_like(p))
    ours = SparseDiT(DenoiserConfig(**TINY))
    ours.load_weights([(k, mx.array(v.numpy())) for k, v in ref.state_dict().items()], strict=True)
    return ref, ours


def _rel(a: mx.array, b: torch.Tensor) -> float:
    want = b.detach().numpy()
    return float(np.abs(np.array(a) - want).max() / np.abs(want).max())


def test_window_partition_groups_like_upstream() -> None:
    coords = _coords()
    for shift in (0, 2):
        fwd, _, lens = sparse_atten.calc_window_partition(coords, 4, shift)
        ours = window_partition(coords.numpy(), 4, shift)
        assert list(ours.lengths) == lens
        bounds = np.cumsum([0, *lens])
        theirs_sets = [set(fwd[a:b].tolist()) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        order = np.array(ours.order)
        ours_sets = [set(order[a:b].tolist()) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        assert ours_sets == theirs_sets
        assert np.array_equal(order[np.array(ours.inverse)], np.arange(len(coords)))


def test_full_denoiser_matches_upstream() -> None:
    ref, ours = _models()
    coords = _coords()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(len(coords), 8**3, generator=g)
    cond = torch.randn(1, 7, TINY["context_dim"], generator=g)
    t = torch.tensor([0.4])
    captured: dict[str, torch.Tensor] = {}
    ref.blocks[-1].register_forward_hook(lambda _m, _a, out: captured.update(s=out))
    ref.decoder.register_forward_hook(lambda _m, _a, out: captured.update(dec=out))
    with torch.no_grad():
        want = ref(x, coords, [slice(0, len(coords))], t, cond)

    layout = token_layout(coords.numpy(), head_dim=16, window_size=4, shift_window=2)
    xm, cm = mx.array(x.numpy()), mx.array(cond.numpy())
    c = ours.embed_time(mx.array(t.numpy()))
    s = ours.run_blocks(ours.x_embedder(xm), c, cm, layout)
    dec = ours.decoder(xm.reshape(-1, 512, 1), s, layout)
    got = ours(xm, mx.array(t.numpy()), cm, layout)

    assert _rel(s, captured["s"]) < 1e-4
    assert _rel(dec, captured["dec"]) < 1e-4
    assert _rel(got, want) < 1e-4
    assert float(mx.abs(got).max()) <= 1.0
