# CUDA-op ledger — Direct3D-V3 → MLX

What in the reference needs CUDA, and what replaces it here. Source read on 2026-12-09 from the
author's Space, `hf://spaces/wushuang98/Direct3D-V3` (same code as
github.com/DreamTechAI/Direct3D-V3). Statuses updated 2026-12-23 to what was built and the check
that verified it (numbers in `parity.md`).

## Model facts the port depends on

| Item | Value | Source |
|---|---|---|
| Stages | 512, 1024, 1536; output 1024 runs 512→1024 | `pipeline.py` |
| Denoiser | SparseDiT, hidden 1536, depth 17, 16 heads (head_dim 96), patch 8, qk RMSNorm, no qkv bias | `shape_transformers_*/config.json` |
| U-Net skips | blocks `> depth//2` take `skip_linear(cat(skip, x))` then `skip_norm` | `sparse_dit.py` |
| Windows | `window_size` = grid/2 (32/·/96), shift = window/2; heads split 8 unshifted / 8 shifted | config + `Attention.forward` |
| RoPE | 3D, real-pair rotation, `freq_dim = head_dim//2//3 = 16`, padded with identity to 48 pairs, freqs `1/10000^(i/16)` | `SparseRotaryPositionEmbedder` |
| RoPE order | to_q/to_k → RoPE → q_norm/k_norm (RoPE **before** qk-norm) | `Attention.forward` |
| Norms | LayerNorm / RMSNorm computed in fp32 then cast back | `LayerNorm`, `RMSNorm` in `sparse_dit.py` |
| Conditioning | DINOv3 ViT-H/16+, normed outputs of blocks 4, 8, 16, 32 concatenated → 5120 | `image_encoder.py` |
| Image prep | crop to alpha bbox, composite on grey 127, **RGB→BGR flip**, pad square with 255, resize 1536, then bicubic-antialias to stage `image_size`, ImageNet normalise | `utils/image.py`, `image_encoder.py` |
| Sampler | x0-prediction, t: 0→1 linear in `steps`, `x = clamp(x0)·t_next + (1−t_next)·noise`; CFG only where `low < t < high`; uncond = zeros context | `x0_prediction_sampler.py` |
| Decoder | PixelAttentionDecoder: per-patch 8³×8ch, 2 blocks, window attention on compact (1536-d) tokens, 1024-token chunks | `decoder.py` |
| Weights | fp32 safetensors, keys equal `SparseDiT.state_dict()` exactly (no prefix); loaded as fp16 | `checkpoint.py` |
| Coarse mesh | recentred, scaled to extent 1.9, then ×0.5 inside voxelize; shrunk ×0.99 until ≤ `max_tokens` | `voxelization.py` |

## Ops

| # | Op | Reference | Why it's CUDA-only | MLX / Mac replacement | Verified by | Status |
|---|---|---|---|---|---|---|
| 1 | Window self-attention | `flash_attn_qkvpacked_func` / `flash_attn_varlen_qkvpacked_func` | flash-attn is CUDA-only | `core/windows.py`: sort tokens by window, loop over ≤8 (+27 shifted) windows, `mx.fast.scaled_dot_product_attention` per window, B=1. No padding, no mask. | per-block outputs, fp32, worst 2.4e-6 | done |
| 2 | Cross-attention (image) | `flash_attn_varlen_kvpacked_func` | flash-attn | One layout at batch 1, so plain SDPA | same | done |
| 3 | Camera head cross-attn | same as 2 | flash-attn | Not ported: only used with `return_camera`, not in inference | — | skipped |
| 4 | Voxelization | `cudavoxelize.voxelize` (`voxel_kernel.cu`) | custom kernel, one thread per triangle | `core/voxelize.py`: the same 13-axis separating-axis test, vectorised in numpy. A Metal kernel was planned but not needed: voxelising takes 6–30 s per stage, against 18 min for the whole run. Voxel `(i,j,k)` is the cube `[p, p+1/(D−1)]`, `p = idx/(D−1) − 0.5`; bbox widened by 9 voxels. | identical token sets on all 20 inputs at 512 | done |
| 5 | Patch dilation | torch indexing in `voxelize()` | GPU tensors only | numpy; each voxel marks patches `p` and `min(p+1, D−1)` on every axis | same | done |
| 6 | Sparse marching cubes | `sparse_mc.py` (torch `searchsorted`, `unique`) | on GPU tensors | `core/marching.py`, numpy; case table copied from scikit-image into `core/mc_cases.py` (BSD-3) | on the reference SDFs: faces identical, vertices within 1e-6, at 512 and 1024 | done |
| 7 | Hole filling, loop building | `fillhole.cpp::build_boundary_loops1` (CPU) | C++ extension | `core/holes.py`; keeps the `edge_stat % 2` branch choice | upstream's code built for CPU, 20 SDFs at 1024: identical | done |
| 8 | Hole filling, ear clipping | `fillhole_kernel.cu::ear_clipping_batch_kernel` | CUDA, one thread per loop | `core/holes.py`, per loop in numpy; score = turning angle + 10 if the diagonal edge exists; holes needing an edge over 0.30 stay open | same | done |
| 9 | Background removal | BiRefNet, CUDA autocast | `.to("cuda")` hard-coded | Not ported: the input must already be an RGBA cutout | — | out of scope |
| 10 | DINOv3 ViT-H/16+ | transformers `DINOv3ViTModel` | runs anywhere, but torch | `core/dinov3.py`: MLX ViT with 2D RoPE, register tokens, layer scale | features vs reference, fp32, ≤7e-6 | done |
| 11 | Simplification | `pyfqmr` | CPU already | `pyfqmr` as is | — | reused |
| 12 | Qwen clay render | `QwenImage21Pipeline` | not needed | Out of scope (research licence); a normal map can be supplied as the input image | — | out of scope |
| 13 | Coarse mesh | VecShape (vecset DiT + VAE, flash-attn) | flash-attn | `core/dinov2.py`, `vecset_dit.py`, `flow_sampler.py`, `shape_decoder.py` | blocks vs upstream torch, fp32, ≤3e-5 | done (M5) |
| 14 | VecShape region attention | FlashVDM `attend_region` | licence, not CUDA | Dense attention over all 4,096 shape tokens (D4) | dense field vs upstream with every key kept, 1.1e-5 | replaced |
| 15 | VecShape hierarchical grid | FlashVDM coarse-to-fine grid | licence, not CUDA | `core/surface_grid.py`: our own narrow-band refinement, 65³ → 513³ (D4) | coarse meshes vs reference; refine check on 20 inputs | replaced |

## Notes

- `calc_window_partition` uses `torch.argsort` (unstable) on window ids. Attention inside a window is
  permutation-equivariant and the inverse permutation restores order, so tie order can't change
  outputs. Parity can compare token-aligned outputs directly.
- The reference casts the timestep and latents to the context dtype (fp16) before the DiT. The MLX
  port does the same in the fp16 path and stays fp32 in the parity path.
- Torch and MLX RNGs differ: parity injects the reference initial latents and per-step noise.
