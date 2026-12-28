# Decisions

## D1 — Reference outputs come from the Mac only (2026-12-10)

**Decision:** M1 reference outputs come from the original PyTorch code running on the Mac (CPU/MPS).
CUDA-only pieces are replaced by shims: flash-attn → torch SDPA, `cudavoxelize` → numpy SAT port,
`fillhole_cpp` → Python port. There is no GPU run for now.

**Cost of this choice:** the reference contains our own ports of the voxelizer and the hole filler,
so those two can't be proven against the original. They are covered by independent unit tests
instead: a brute-force SAT check, and meshes with known holes. (Since 2026-12-28 the hole filler is
also checked against upstream's own code built for CPU, see parity.md.) Everything else (DINOv3, DiT,
decoder, sampler, marching cubes) runs as the original code, so its parity is real. The coarse
meshes come from VecShape run on the Mac through the same shims (see D2). Parity doesn't depend on
where the coarse mesh comes from.

**Open, revisit later — HF PRO / Jobs:** the account `chmert` is not PRO (checked 2026-12-09). A
1–2 GPU-hour HF Jobs run of the unmodified original would remove both caveats and produce VecShape
coarse meshes. Revisit it only if one of these happens:
- the voxelizer or hole-filler ports can't be validated well enough by unit tests;
- the M3 Chamfer comparison is disputed because the reference contains shims;
- M5 (VecShape) won't run on the Mac at all.

**Reminder:** bring this up with Cagdas at the end (before M4 publish), whatever happened.
The model card must then state that parity was measured against a shimmed Mac reference.

## D2 — VecShape code is fetched, not vendored; part of it is not MIT (2026-12-18)

**Decision:** VecShape's code lives in `reference/third_party/VecShape` at commit `d92b1cb`. It is
gitignored and fetched with the commands in `reference/third_party/README.md`. It runs on the Mac
only, as the source of the coarse meshes for M1. There is no CUDA kernel in it. Its only CUDA
dependency is dense `flash_attn_func`, which the shim now covers. Three hardcoded CUDA calls in its
pipeline are patched by the runner, not edited in the file.

**Licence finding:** the package is "MIT AND LicenseRef-Tencent-Hunyuan-FlashVDM". The decoder's
region attention (`decoder.py`) and the hierarchical grid evaluation (`mesh.py`) come from FlashVDM.
They stay under the Tencent Hunyuan FlashVDM Community License: no rights in the EU, UK or South
Korea; the licence text must ship with any copy; modified files must say so; acceptable-use policy
applies. Direct3D-V3 itself, and v1 of this port (M0–M4), contain none of that code.

**Consequence for M5 (VecShape port):** porting those two parts makes the MLX port a FlashVDM
derivative under the same terms. Choose before M5: (a) publish M5 under MIT + FlashVDM with the
NOTICE and territory restriction, (b) replace region attention with plain dense attention and the
hierarchical grid with a dense grid (MIT, slower), or (c) keep M5 private.

## D3 — The release repo is the upstream layout in fp16 (2026-12-22)

**Decision:** `chmert/Direct3D-V3-mlx` holds `model_index.json`, `config.json`, `LICENSE` and
`shape_transformers_{512,1024,1536}/{config.json,model.safetensors}`, exactly like
`wushuang98/Direct3D-V3`. The only change is fp16 storage (7.5 GB instead of 15 GB). The tensor names stay the same, so one loader reads both
repos and `DIRECT3D_MODEL=wushuang98/Direct3D-V3` gives fp32. Each file's metadata records
`source: wushuang98/Direct3D-V3@eb07ea6…`. Loading it in fp16 is bit-identical to casting the
originals (checked for all three stages, 2026-12-22). There is no 8-bit build. fp16 already meets
the M3 bar, and quantising has not been measured. The CLI downloads only the stages a run
needs.

## D4 — VecShape ships MIT only: no FlashVDM code (2026-12-22)

**Decision (Cagdas, resolving D2):** option (b). The MLX VecShape port includes neither FlashVDM-derived
piece:
- **Region attention → dense attention.** Every field query attends to all 4,096 shape features.
  This changes the field slightly from upstream (see parity.md, M5) and makes the field's
  attention about 3× as expensive.
- **Hierarchical grid → our own narrow-band refinement** (`core/surface_grid.py`), written
  independently. It is not a clean-room rewrite, because upstream's version was read while
  porting the MIT parts. It implements the same general idea (evaluate a coarse lattice, refine
  only near the surface) with its own structure and parameters.

**Why:** the whole port stays MIT and can be published anywhere. Exact parity with upstream's
coarse meshes is not needed, because Direct3D-V3 recentres and rescales the coarse mesh and
uses it only to pick the sparse tokens.

**Consequence:** the M5 coarse meshes are compared with the reference coarse meshes by Chamfer
distance, and then by what the Direct3D refine produces from them, not bit for bit.
