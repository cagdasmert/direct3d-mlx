# Reference harness (developers)

How the parity numbers in `parity.md` were produced. None of this is needed to run the package.
The reference is the original PyTorch code, run on the Mac with CUDA-only ops replaced by this
package's numpy ports (`reference/shims/`). Decisions: `decisions.md`. Test inputs:
`assets/test_inputs.json` (20 RGBA images pinned to an upstream revision, not copied).

## Weights

The reference runs use local snapshots pinned to these revisions. Any download tool works; the
commands below use the Hugging Face CLI.

```bash
hf download wushuang98/Direct3D-V3 --revision eb07ea6f671a7424d365b41ca0119cb981c158b3
hf download wushuang98/VecShape --revision 91ce3b055dd3564e5db9f519e5a63195ce640050
hf download facebook/dinov2-large   # VecShape's image encoder
hf download facebook/dinov3-vith16plus-pretrain-lvd1689m   # gated: approved access + `hf auth login`
```

Nothing in the code knows where the cache is. Pass local snapshot dirs; below, `$D3`, `$VECSHAPE`, `$DINOV2` and `$DINOV3` stand for them.

**1. Coarse meshes** (VecShape on the Mac; code fetched per `reference/third_party/README.md`).
All 20 test inputs, or `--ids 2 6` for a few, or `--image x.png` for one RGBA file:

```bash
uv run --group reference python reference/make_coarse.py \
  --manifest assets/test_inputs.json \
  --images "$D3/assets/input_imgs" \
  --model "$VECSHAPE" \
  --encoder "$DINOV2"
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
  --model "$D3" \
  --encoder "$DINOV3" \
  --image "$D3/assets/input_imgs/6.png" \
  --coarse reference/out/coarse/6_coarse.obj
```

## Parity runs

- `reference/parity_run.py`: the MLX cascade against the reference dumps, per stage (Chamfer-L1,
  F@0.005, and the same after removing a translation). `--coarse-dir` refines other coarse
  meshes; `--seed` replays different torch noise for a sampling-variation baseline.
- `reference/coarse_parity_run.py`: MLX VecShape coarse meshes against the reference ones.
- `uv run pytest -m slow tests/parity`: per-block checks against the reference dumps and
  upstream's torch modules.
