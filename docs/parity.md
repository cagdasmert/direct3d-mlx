# Parity

Error is `max |mlx - ref| / max |ref|` over the whole tensor. Bar: fp32 ≤ 1e-4 (plan, M2).

## M2: 512 stage, per block (input 2, fp32, 2026-12-21)

Reference: `reference/out/ref/2.npz`, the Mac fp32 torch run's first denoiser call (t = 0,
13,825 tokens, 8 regular and 15 shifted windows). Each block gets the reference input of that
block, so the errors do not compound. `tests/parity/test_stage512_parity.py` checks them.

| Part | Max rel. error |
|---|---|
| t_embedder, x_embedder | < 1e-4 (pass) |
| blocks 0–16 | worst 2.4e-6, mean 1.3e-6 |
| decoder | 9.2e-7 |
| whole denoiser call from the inputs (clamped SDF) | 6.3e-6 |

Run: `uv run pytest -m slow tests/parity` (40 s; needs the weights and the dump).
Peak MLX memory 7.8 GB fp32. Not yet timed: the run above shared the GPU with the torch batch.

## M2: DINOv3 image context (fp32, 2026-12-21)

From the input image file to `stage{S}/context` `[1, tokens, 5120]`: RGBA crop, grey
composite, BGR flip, square pad, PIL bilinear to 1536, antialiased bicubic to the stage size,
ImageNet normalisation, ViT-H/16+, final-norm features of blocks 4/8/16/32.
`tests/parity/test_dinov3_parity.py` checks them.

| Input | 512 (1,029 tokens) | 1024 (4,101 tokens) |
|---|---|---|
| 2 | 2.0e-6 | 2.6e-6 |
| 6 | 2.5e-6 | 7.0e-6 |

The 1536 prep is bit-identical to upstream's `prepare_image`, and the bicubic resize is within
2e-6 of torch's (`tests/reference/test_dinov3_upstream.py`). Encoder time on the M4 Pro (GPU
otherwise idle): 0.4 s at 512 and 1.8 s at 1024, against 0.8 s and 2.0 s for torch MPS in the
reference runs. Peak 4.0 GB fp32.

## M2: sampler and sparse marching cubes (input 2, fp32, 2026-12-21)

**Sampler.** All 15 steps at 512 with CFG 4.0, replaying the reference's torch noise
(`Generator().manual_seed(2026 + 512)`), against `stage512/sdf` (13,825 × 512 values): max
error 1.8e-4, median 0, one sign flip in 7.1M values. `timesteps()` reproduces
`torch.linspace` on CPU and MPS bit for bit (float32 step, fused multiply-add). Outside
`cfg_interval` the sampler skips the unconditional call (3 of 30 calls at 15 steps). On a
random tiny model, CFG ×4 amplifies a few rounding-sensitive values to ~1e-3 over 5 steps,
whether or not that call is skipped. Without CFG they stay under 1e-4
(`tests/reference/test_sampler_marching_upstream.py`).

**Marching cubes plus hole filling**, on the reference SDFs: faces identical and vertices within
1e-6 at 512 (threshold 0.1, 2.27M faces) and 1024 (threshold 0.0, 10.8M faces). numpy on the
CPU takes 3.6 s at 512 and 16.3 s at 1024, against 5.2 s and 21.7 s for the torch MPS reference.
