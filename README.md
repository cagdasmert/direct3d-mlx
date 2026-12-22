# direct3d-mlx

MLX port of [Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3) (MIT): it refines a coarse mesh plus an RGBA image into a detailed mesh on Apple silicon. **Status: M5 (VecShape port) in progress**: photo → coarse mesh works in MLX, all MIT (dense attention and our own surface grid, D4); the 20-input check is running. M4 release prepared, not published. M3 parity passes on all 20 test inputs (`docs/parity.md`). The fp16 weights for `chmert/Direct3D-V3-mlx` are built with `python -m direct3d_mlx convert SRC DST`, and its model card is `hub/README.md`.
How to run: `uv run python -m direct3d_mlx cutout.png --coarse coarse.obj -o mesh.glb` (`--resolution 512|1024|1536`, `--dtype fp16|bf16|fp32`, `--model-dir`/`--encoder-dir` for local snapshots, else the Hub: `chmert/Direct3D-V3-mlx`, or set `DIRECT3D_MODEL=wushuang98/Direct3D-V3` for the fp32 originals). No coarse mesh yet? `uv run python -m direct3d_mlx coarse cutout.png -o coarse.obj` makes one with VecShape (about 10 min on an M4 Pro; `wushuang98/VecShape` and `facebook/dinov2-large` from the Hub, or `--model-dir`/`--encoder-dir`).
Worth stealing: `core/windows.py` (sparse shifted-window attention without flash-attn), `core/voxelize.py` (the CUDA triangle→voxel SAT kernel in numpy) and `core/marching.py` + `core/holes.py` (sparse marching cubes and hole filling). `docs/ops.md` lists every CUDA op and its replacement.

Plan and PRD: `~/work/WS/hgf/I18-mlx-3d-port/S10-mlx-3d-port.md`. Decisions: `docs/decisions.md`. Test inputs: `assets/test_inputs.json` (20 RGBA images pinned to an upstream revision, not copied).

## Weights

Downloaded with `modelctl` to the external drive and pinned to the revisions the reference uses:

```bash
modelctl pull wushuang98/Direct3D-V3 --to external --revision eb07ea6f671a7424d365b41ca0119cb981c158b3 --exclude assets/teaser.png
modelctl pull wushuang98/VecShape --to external --revision 91ce3b055dd3564e5db9f519e5a63195ce640050
modelctl pull facebook/dinov2-large --to external   # VecShape's image encoder
modelctl pull facebook/dinov3-vith16plus-pretrain-lvd1689m --to external   # gated: needs approved access + `hf auth login`
```

Nothing in the code knows where the cache is. Pass local snapshot dirs.

**1. Coarse meshes** (VecShape on the Mac; code fetched per `reference/third_party/README.md`).
All 20 test inputs, or `--ids 2 6` for a few, or `--image x.png` for one RGBA file:

```bash
uv run --group reference python reference/make_coarse.py \
  --manifest assets/test_inputs.json \
  --images "$(modelctl path wushuang98/Direct3D-V3)/assets/input_imgs" \
  --model "$(modelctl path wushuang98/VecShape)" \
  --encoder "$(modelctl path facebook/dinov2-large)"
```

Writes `reference/out/coarse/<id>_coarse.obj` plus a `.json` with provenance and timing. Inputs
that already have an OBJ are skipped. Defaults match upstream: 4096 latents, 50 steps, CFG 5.0,
fp16 on MPS.

Measured on the M4 Pro (48 GB), 2026-12-19: 10–24 min per input. About 9–19 min of that is
sampling and 1–4 min is evaluating the 512³ grid; peak RSS is about 22 GB. The grid step can
exhaust memory: 4 of 20 inputs were SIGKILLed there (exit 137) and succeeded when rerun. Run one
id per process and loop until every OBJ exists; finished inputs are skipped.

**2. Direct3D-V3 reference dumps** (needs DINOv3):

```bash
uv run --group reference python reference/dump_reference.py \
  --model "$(modelctl path wushuang98/Direct3D-V3)" \
  --encoder "$(modelctl path facebook/dinov3-vith16plus-pretrain-lvd1689m)" \
  --image "$(modelctl path wushuang98/Direct3D-V3)/assets/input_imgs/6.png" \
  --coarse reference/out/coarse/6_coarse.obj
```
