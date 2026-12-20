"""Stand-in for `flash_attn` on machines without CUDA: same entry points, torch SDPA inside.

Only the signatures Direct3D-V3 and VecShape call are provided. Non-causal, default scale
1/sqrt(head_dim), no dropout, as both references use. Each varlen segment runs as its own
batch-1 SDPA.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q `[L, H, D]`, k/v `[S, H, D]` → `[L, H, D]`."""
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    )
    return out[0].transpose(0, 1)


def _bounds(cu_seqlens: torch.Tensor) -> list[tuple[int, int]]:
    edges = cu_seqlens.tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def flash_attn_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *args: object, **kwargs: object
) -> torch.Tensor:
    """q `[B, L, H, D]`, k/v `[B, S, H, D]` → `[B, L, H, D]` (VecShape's dense attention)."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def flash_attn_qkvpacked_func(qkv: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
    """qkv `[B, N, 3, H, D]` → `[B, N, H, D]`."""
    q, k, v = qkv.unbind(dim=2)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int, *args: object, **kwargs: object
) -> torch.Tensor:
    """qkv `[T, 3, H, D]` → `[T, H, D]`, attention only within each segment."""
    q, k, v = qkv.unbind(dim=1)
    parts = [_sdpa(q[a:b], k[a:b], v[a:b]) for a, b in _bounds(cu_seqlens)]
    return torch.cat(parts, dim=0)


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *args: object,
    **kwargs: object,
) -> torch.Tensor:
    """q `[Tq, H, D]`, kv `[Tk, 2, H, D]` → `[Tq, H, D]`; q segment i attends to kv segment i."""
    k, v = kv.unbind(dim=1)
    parts = [
        _sdpa(q[qa:qb], k[ka:kb], v[ka:kb])
        for (qa, qb), (ka, kb) in zip(_bounds(cu_seqlens_q), _bounds(cu_seqlens_k), strict=True)
    ]
    return torch.cat(parts, dim=0)
