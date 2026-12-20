# CUDA-op ledger — Direct3D-V3 → MLX

What in the reference needs CUDA, and what replaces it here. Source read on 2026-12-09 from the
author's Space, `hf://spaces/wushuang98/Direct3D-V3` (same code as
github.com/DreamTechAI/Direct3D-V3). Status: **planned** until a parity test proves the replacement.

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

| # | Op | Reference | Why it's CUDA-only | MLX / Mac replacement | Parity check | Status |
|---|---|---|---|---|---|---|
| 1 | Window self-attention | `flash_attn_qkvpacked_func` / `flash_attn_varlen_qkvpacked_func` | flash-attn is CUDA-only | Sort tokens by window (`calc_window_partition`, numpy), loop over ≤8 (+27 shifted) windows, `mx.fast.scaled_dot_product_attention` per window, B=1. No padding, no mask. | per-block output vs reference, fp32 ≤1e-4 | planned |
| 2 | Cross-attention (image) | `flash_attn_varlen_kvpacked_func` | flash-attn | Single layout at batch 1 → plain SDPA, q `[1,H,N,D]`, kv `[1,H,M,D]` | same | planned |
| 3 | Camera head cross-attn | same as 2 | flash-attn | same as 2; only used with `return_camera` (not in inference path) | — | skip v1 |
| 4 | Voxelization | `cudavoxelize.voxelize` (`voxel_kernel.cu`) | custom kernel, one thread per triangle | Same algorithm as an `mx.fast.metal_kernel` (one thread per triangle, races only write `true`). Numpy SAT version kept as the readable reference for tests. Semantics: voxel `(i,j,k)` is the cube `[p, p+1/(D−1)]`, `p = idx/(D−1) − 0.5`; 13-axis separating-axis test; bbox widened by `int(threshold+1)=9` voxels (search range only). | identical occupied patch coords | planned |
| 5 | Patch dilation | torch indexing in `voxelize()` | runs on GPU tensors only | numpy/MLX scatter; each voxel marks patches of `p` and `min(p+1, D−1)` on every axis (8 combos) | identical coords | planned |
| 6 | Sparse marching cubes | `sparse_mc.py` (torch ops: `searchsorted`, `unique`) | not CUDA-bound, but on GPU tensors | numpy port; MC table from `skimage.measure._marching_cubes_lewiner_luts.CASESCLASSIC` (vendor the table to avoid the private import) | identical faces given identical SDF | planned |
| 7 | Hole filling, loop building | `fillhole.cpp::build_boundary_loops1` (CPU) | C++ extension | Python port, `std::map` → iterate sorted vertex ids; keep the `edge_stat % 2` branch choice exactly | identical loops | planned |
| 8 | Hole filling, ear clipping | `fillhole_kernel.cu::ear_clipping_batch_kernel` | CUDA, one thread per loop | Python/numpy per loop (loops are independent and small). Score = turning angle (reflex → 2π−θ via loop normal) + 10 if the diagonal edge already exists | added faces equal; float32 `acos` ties may differ → compare as sets, allow ≤0.1% | planned |
| 9 | Background removal | BiRefNet, CUDA autocast | `.to("cuda")` hard-coded | Not ported. Input must be RGBA (P7's SAM3 mask). Optional extra: BiRefNet via torch on MPS. | — | out of v1 |
| 10 | DINOv3 ViT-H/16+ | transformers `DINOv3ViTModel` | runs anywhere, but torch | MLX ViT with 2D RoPE, register tokens, layer scale; start from mlx-vlm's DINOv3 in `mlx-community/sam-3d-body-dinov3-bf16` | per-layer features vs reference | planned |
| 11 | Simplification | `pyfqmr` | CPU already | reuse `pyfqmr` as-is | — | reuse |
| 12 | Qwen clay render | `QwenImage21Pipeline` | not needed | out of scope (research licence); caller may supply a normal map | — | out |
| 13 | Coarse mesh | VecShape (flash-attn vecset DiT + VAE) | flash-attn | v1: user-supplied or MLX Hunyuan3D-2.1; port in M5 | orientation check in M1 | M5 |

## Notes

- `calc_window_partition` uses `torch.argsort` (unstable) on window ids. Attention inside a window is
  permutation-equivariant and the inverse permutation restores order, so tie order can't change
  outputs. Parity can compare token-aligned outputs directly.
- The reference casts the timestep and latents to the context dtype (fp16) before the DiT. The MLX
  port should do the same in the fp16 path and stay fp32 in the parity path.
- Torch and MLX RNGs differ: parity injects the reference initial latents and per-step noise.
