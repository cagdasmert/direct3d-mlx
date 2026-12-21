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
