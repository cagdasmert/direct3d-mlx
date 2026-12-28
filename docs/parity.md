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

## M3: full cascade (512 → 1024), mesh against mesh

`reference/parity_run.py` runs `pipeline.generate` with each reference's noise replayed and
compares each stage's mesh (before simplification) with the reference mesh. Chamfer-L1 is the
mean of both directions' mean point-to-triangle distance from 500k area-weighted samples per
side. F-score uses τ = 0.005. Everything is in the shared [-0.5, 0.5]³ frame. Proposed bar at
1024: Chamfer-L1 ≤ 1e-3 and F ≥ 0.95.

Input 2, MLX fp32 (2026-12-21):

| Stage | Faces MLX / ref | Chamfer-L1 | F@0.005 | Max distance | MLX time | torch MPS time |
|---|---|---|---|---|---|---|
| 512 | 2,271,776 / 2,271,784 | 8.2e-9 | 1.000000 | 1.5e-4 | 178 s | 223 s |
| 1024 | 10,832,210 / 10,832,226 | 9.8e-9 | 1.000000 | 2.5e-4 | 1,415 s | 1,684 s |

Whole run 26.5 min against 32 min for the reference; peak MLX memory 17.5 GB.

### All 20 inputs, MLX fp16 (2026-12-22)

| Input | 512 Chamfer | 1024 tokens MLX / ref | 1024 faces MLX / ref | 1024 Chamfer | 1024 F@0.005 | 1024 max distance | Run min MLX / ref | Peak MLX GB |
|---|---|---|---|---|---|---|---|---|
| 0 | 8.3e-06 | 61,564 / 61,567 | 7.29M / 7.27M | 4.4e-04 | 0.9997 | 9.7e-03 | 18.3 / 27.9 | 11.0 |
| 2 | 7.1e-06 | 60,769 / 60,795 | 10.50M / 10.83M | 4.4e-04 | 0.9998 | 7.3e-03 | 20.5 / 31.8 | 11.9 |
| 6 | 1.2e-05 | 55,555 / 55,550 | 8.22M / 8.05M | 4.9e-04 | 0.9986 | 8.4e-03 | 19.0 / 28.7 | 10.4 |
| 10 | 1.3e-05 | 53,332 / 53,342 | 7.79M / 7.99M | 5.2e-04 | 0.9992 | 1.1e-02 | 16.9 / 25.7 | 10.1 |
| 11 | 9.0e-06 | 80,785 / 80,793 | 10.08M / 10.28M | 4.3e-04 | 0.9995 | 8.4e-03 | 26.4 / 40.3 | 13.2 |
| 16 | 1.4e-05 | 59,983 / 60,000 | 11.76M / 11.56M | 5.7e-04 | 0.9988 | 1.7e-02 | 21.9 / 33.0 | 10.8 |
| 20 | 1.1e-05 | 71,677 / 71,684 | 11.70M / 11.63M | 5.1e-04 | 0.9979 | 1.7e-02 | 22.5 / 34.3 | 12.2 |
| 30 | 9.7e-06 | 38,917 / 38,925 | 5.12M / 5.18M | 4.6e-04 | 0.9996 | 7.9e-03 | 11.7 / 19.7 | 8.5 |
| 41 | 8.7e-06 | 43,585 / 43,602 | 6.30M / 6.24M | 4.7e-04 | 0.9989 | 7.7e-03 | 13.3 / 20.1 | 9.1 |
| 42 | 7.0e-06 | 78,566 / 78,578 | 8.89M / 9.49M | 3.7e-04 | 0.9999 | 7.3e-03 | 24.8 / 55.5 | 13.1 |
| 43 | 1.6e-05 | 52,980 / 52,969 | 6.80M / 6.84M | 4.6e-04 | 0.9989 | 2.5e-02 | 18.2 / 27.6 | 10.1 |
| 44 | 1.0e-05 | 69,315 / 69,333 | 9.18M / 9.56M | 4.5e-04 | 0.9992 | 9.8e-03 | 23.6 / 35.9 | 11.8 |
| 68 | 9.1e-06 | 54,360 / 54,384 | 7.21M / 7.14M | 4.8e-04 | 0.9990 | 1.4e-02 | 18.3 / 33.1 | 10.2 |
| 78 | 1.3e-05 | 33,810 / 33,791 | 5.85M / 5.81M | 5.4e-04 | 0.9990 | 9.0e-03 | 10.3 / 15.6 | 8.3 |
| 79 | 1.2e-05 | 56,619 / 56,630 | 8.61M / 8.62M | 5.0e-04 | 0.9993 | 8.8e-03 | 18.0 / 28.1 | 10.3 |
| 80 | 9.6e-06 | 53,361 / 53,299 | 6.28M / 6.32M | 4.6e-04 | 0.9999 | 6.9e-03 | 16.7 / 30.1 | 10.1 |
| 81 | 7.2e-06 | 48,456 / 48,450 | 5.85M / 5.88M | 3.4e-04 | 0.9998 | 8.9e-03 | 14.1 / 21.7 | 10.4 |
| 88 | 1.7e-05 | 75,542 / 75,553 | 13.46M / 13.32M | 5.8e-04 | 0.9991 | 9.6e-03 | 23.6 / 35.7 | 13.8 |
| 89 | 1.3e-05 | 37,272 / 37,279 | 3.75M / 3.75M | 4.2e-04 | 0.9993 | 9.4e-03 | 10.4 / 15.6 | 8.3 |
| 90 | 9.7e-06 | 33,193 / 33,196 | 4.15M / 4.17M | 4.5e-04 | 0.9997 | 7.6e-03 | 9.2 / 21.4 | 8.1 |

**Bar met on all 20.** 1024 Chamfer-L1: mean 4.7e-4, worst 5.8e-4 (input 88). F@0.005: mean 0.9993,
worst 0.9979 (input 20). At 512 every input has the reference's exact token set, Chamfer
7e-6 to 1.7e-5 and F ≥ 0.9999.

**Why 1024 is ~40× worse than 512.** The fp16 512 mesh differs from the reference by a few
hundredths of a voxel, so voxelising it for 1024 adds or drops 3 to 62 of ~60k tokens
(no input matched exactly). Noise is drawn as one `[tokens, …]` tensor, so every token after the
first difference gets a different noise row and that region is a different sample. The 1024
numbers therefore measure sampling variation more than fp16 error; the fp32 run above, with
identical tokens, scores 9.8e-9.

Checked on input 2 (2026-12-22): running the fp16 1024 stage on the *reference* 512 mesh gives
the reference's exact 60,795 tokens, 10,833,204 faces against 10,832,226, Chamfer-L1 5.4e-6,
F@0.005 1.000000, max distance 1.5e-3. So fp16 rounding on its own costs about 5e-6; the 4.4e-4
in the cascade comes from the token-set change.

**Speed.** fp16 MLX is 1.6× faster than the torch MPS reference end to end (sampling 1.61× at
512, 1.68× at 1024). Peak MLX memory 8.1–13.8 GB, so 1024 fits comfortably in 36 GB.

## M5: VecShape blocks (2026-12-22)

`tests/reference/test_vecshape_upstream.py` compares each piece with upstream VecShape
(`d92b1cb`) on tiny random configs. It covers image prep, DINOv2, a DiT forward, the sampler
with and without CFG, the decoder and the field. All pass at 1e-4. The field test uses upstream's
region attention with `key_divisor=1`, which keeps every key and so is plain dense attention.

`tests/parity/test_vecshape_parity.py` uses the released weights, input 2 for DINOv2, and the
upstream torch modules on the CPU in fp32:

| Block | Max relative error |
|---|---|
| DINOv2-L, MLX fp32 | 1.0e-5 |
| DINOv2-L, MLX fp16 (Linear weights fp16, norms fp32, as under autocast) | 1.9e-3 |
| DiT forward, 4,096 random latents, t = 0.5 | 2.9e-5 |
| VAE decoder transformer, 4,096 random latents | 5.4e-6 |
| Field at 20k random points, dense attention | 1.1e-5 |

Upstream's region attention, which keeps the top third of the keys per region (FlashVDM),
against dense attention on the same random latents: mean |Δ| 0.13 and sign changes at 0.22% of
points. Random latents are not a real shape, so this only shows that the two differ. It is not
the effect on a mesh.

### Coarse mesh, input 2 (MLX fp16, 2026-12-22)

`reference/coarse_parity_run.py` replays the reference noise and runs `pipeline.coarse_mesh`. It
uses dense attention and our own narrow-band grid (D4): a 65³ lattice refined three times to 513³.
The mesh is compared with the reference coarse OBJ in upstream's frame.

| | MLX fp16 | Reference (torch MPS fp16) |
|---|---|---|
| Chamfer-L1 / F@0.005 / max distance | 1.4e-3 / 0.971 / 3.8e-2 | — |
| Faces | 2,411,810 | 2,338,738 |
| Sampling, 50 steps | 527 s | 561 s |
| Field evaluation | 79 s (6.8M queries) | 179 s |
| Whole run | 607 s | 751 s |
| Peak memory | 22.6 GB (MLX; while loading the fp32 DiT) | 21.7 GB (RSS) |

These coordinates are in VecShape's [-1.01, 1.01]³ frame, twice the size of Direct3D's.
Direct3D-V3 recentres and rescales the coarse mesh before voxelising it. Voxelised for the 512
stage, our mesh gives 13,798 tokens against the reference mesh's 13,825; 13,461 are shared
(IoU 0.95). The refine therefore starts from a slightly different token set, so its result is
compared by Chamfer distance, not exactly.

### Refine from the MLX coarse mesh, input 2 (fp16, 2026-12-22)

`parity_run.py --coarse-dir reference/out/mlx_coarse/fp16` runs the Direct3D-V3 cascade on our
coarse mesh instead of the reference one, with the reference's Direct3D noise. Each stage is
compared with the reference mesh built from the reference coarse mesh:

| Stage | Coarse mesh | Tokens (ref) | Faces (ref) | Chamfer-L1 | F@0.005 | Max distance |
|---|---|---|---|---|---|---|
| 512 | reference (M3) | 13,825 (13,825) | 2.27M (2.27M) | 7.1e-6 | 1.0000 | 2.6e-3 |
| 512 | MLX VecShape | 13,798 (13,825) | 2.37M (2.27M) | 1.4e-3 | 0.9656 | 2.2e-2 |
| 1024 | reference (M3) | 60,769 (60,795) | 10.50M (10.83M) | 4.4e-4 | 0.9998 | 7.3e-3 |
| 1024 | MLX VecShape | 61,888 (60,795) | 11.10M (10.83M) | 2.6e-3 | 0.8255 | 2.3e-2 |

From our coarse mesh the 1024 result misses the M3 bar (Chamfer ≤ 1e-3, F ≥ 0.95). That bar
measures the port given identical inputs, and here the input differs: 5% of the 512 tokens
differ, so most tokens get a different noise row and the refine draws a different sample from
the start. There is not yet a baseline for how far two valid samples of the same object are
apart.

### Sampling-variation baseline, input 2 (fp16, 2026-12-22)

`parity_run.py --seed 2027` refines the *reference* coarse mesh with different torch noise.
That gives the distance between two valid samples of the same object.

The cascade centres each stage's input mesh on its bounding box. So any change in the 512 mesh's
outer extent moves the whole 1024 mesh. Our 512 mesh reaches 0.009 further in −y than the
reference's. Its bounding-box centre moves by (−0.0018, −0.0045, −0.0002), and translation-only
ICP finds the same shift in the 1024 output: (−0.0018, −0.0048, −0.0004). With the shift removed:

| 1024 result vs reference | Shift removed | Chamfer-L1 | F@0.005 |
|---|---|---|---|
| Reference coarse, seed 2027 (baseline) | (−0.0006, −0.0013, 0.0003) | 1.28e-3 → 1.16e-3 | 0.975 → 0.981 |
| MLX coarse, seed 2026 | (−0.0018, −0.0048, −0.0004) | 2.57e-3 → 1.46e-3 | 0.826 → 0.965 |

Most of the drop in the raw score is this frame shift, not a change of shape. Once aligned,
our coarse path is somewhat further from the reference than one reseeded sample (1.46e-3 against
1.16e-3). That gap is about as large as the spread to expect from a single baseline sample, so
it needs more inputs and seeds before it can be read as a quality loss.

### Refine from the MLX coarse mesh, all 20 inputs (fp16, 1024, 2026-12-23)

The same two checks as for input 2, on every input: our coarse mesh with the reference's noise,
and the reference's coarse mesh with different noise (seed 2027, the baseline). Cells are
Chamfer-L1 / F@0.005 against the reference's 1024 mesh. "Aligned" removes the translation found
by trimmed ICP; "shift" is its length for our coarse mesh.

| Input | Ours, raw | Ours, aligned | Shift | Baseline, raw | Baseline, aligned |
|---|---|---|---|---|---|
| 0 | 2.1e-03 / 0.917 | 2.0e-03 / 0.923 | 0.001 | 1.6e-03 / 0.964 | 1.4e-03 / 0.967 |
| 2 | 2.6e-03 / 0.826 | 1.5e-03 / 0.965 | 0.005 | 1.3e-03 / 0.975 | 1.2e-03 / 0.981 |
| 6 | 2.1e-03 / 0.910 | 2.1e-03 / 0.913 | 0.001 | 1.6e-03 / 0.948 | 1.6e-03 / 0.949 |
| 10 | 3.7e-02 / 0.104 | 3.4e-03 / 0.852 | 0.079 | 2.4e-03 / 0.894 | 1.8e-03 / 0.938 |
| 11 | 2.0e-03 / 0.929 | 1.8e-03 / 0.939 | 0.002 | 1.3e-03 / 0.977 | 1.2e-03 / 0.978 |
| 16 | 2.1e-03 / 0.909 | 2.0e-03 / 0.912 | 0.001 | 1.6e-03 / 0.954 | 1.6e-03 / 0.955 |
| 20 | 2.6e-02 / 0.195 | 2.1e-03 / 0.903 | 0.085 | 1.7e-03 / 0.941 | 1.7e-03 / 0.942 |
| 30 | 2.7e-03 / 0.893 | 1.6e-03 / 0.960 | 0.004 | 2.5e-03 / 0.915 | 1.4e-03 / 0.974 |
| 41 | 9.2e-03 / 0.374 | 2.0e-03 / 0.939 | 0.029 | 1.6e-03 / 0.967 | 1.4e-03 / 0.974 |
| 42 | 2.3e-03 / 0.891 | 1.6e-03 / 0.977 | 0.003 | 1.4e-03 / 0.978 | 1.4e-03 / 0.980 |
| 43 | 2.7e-03 / 0.866 | 2.3e-03 / 0.901 | 0.003 | 1.9e-03 / 0.944 | 1.6e-03 / 0.955 |
| 44 | 3.0e-03 / 0.811 | 2.7e-03 / 0.865 | 0.003 | 2.0e-03 / 0.924 | 1.8e-03 / 0.932 |
| 68 | 3.9e-03 / 0.723 | 3.3e-03 / 0.787 | 0.007 | 1.8e-03 / 0.943 | 1.6e-03 / 0.947 |
| 78 | 2.0e-03 / 0.920 | 1.9e-03 / 0.923 | 0.001 | 1.5e-03 / 0.955 | 1.5e-03 / 0.956 |
| 79 | 2.2e-03 / 0.906 | 2.0e-03 / 0.913 | 0.002 | 2.5e-03 / 0.861 | 1.4e-03 / 0.960 |
| 80 | 3.4e-03 / 0.886 | 3.3e-03 / 0.904 | 0.002 | 2.5e-03 / 0.898 | 1.3e-03 / 0.986 |
| 81 | 1.4e-03 / 0.975 | 1.4e-03 / 0.975 | 0.001 | 1.2e-03 / 0.984 | 1.1e-03 / 0.985 |
| 88 | 3.7e-03 / 0.706 | 2.6e-03 / 0.837 | 0.008 | 2.2e-03 / 0.894 | 2.0e-03 / 0.915 |
| 89 | 2.3e-03 / 0.986 | 1.9e-03 / 0.977 | 0.002 | 9.6e-04 / 0.984 | 1.1e-03 / 0.987 |
| 90 | 4.5e-03 / 0.662 | 2.2e-03 / 0.900 | 0.011 | 2.5e-03 / 0.905 | 1.5e-03 / 0.971 |
| **Median** | 2.6e-3 / 0.889 | 2.0e-3 / 0.913 | | 1.7e-3 / 0.946 | 1.5e-3 / 0.964 |

Aligned, our coarse path is further from the reference than the baseline on all 20 inputs, by a
median factor of 1.4 (1.15 to 2.4). Raw, it is further on 19 of 20. The baseline shares the
reference's coarse mesh, so it leaves out the variation of the coarse stage itself. The next
section measures that on two inputs.

The worst raw scores (inputs 10, 20 and 41) are mostly a displaced object, not a different shape.
On 10 and 20 our coarse mesh has a small extra part that the reference's lacks. It lengthens the
bounding box the cascade centres on, so the whole object moves by about 0.08.
On 41 it is the reverse: our mesh ends 0.13 short in +y (VecShape's frame, twice the size), which
moves the object by 0.03. That was a fault in our grid, fixed since (see the end of this page); the
table was measured before the fix. The ICP starts from
the best of 27 shifts that line up the ends of the two bounding boxes, because from zero it cannot
recover a shift larger than its 0.01 trim distance.

### Where the coarse gap comes from (inputs 10 and 41, 2026-12-23)

One change at a time, starting from the reference setup. Its rerun reproduces the reference OBJ
byte for byte. Chamfer-L1 between coarse meshes, in VecShape's frame:

| Change | Input 10 | Input 41 |
|---|---|---|
| Region attention → dense attention | 7.5e-5 | 2.4e-5 |
| Upstream's grid → ours | 7.5e-5 | 9.4e-5 |
| Torch MPS fp16 sampling → MLX fp16 sampling | 5.0e-3 | 2.2e-3 |
| All three (what the port ships) | 5.0e-3 | 2.2e-3 |

The sampling gap is amplified rounding. Both samplers start from the same latents, are 1e-4 apart
(relative) after one step, and drift smoothly to about 0.2 by the last. Controls:

| Pair | Final latents, 10 / 41 | Coarse mesh, 10 / 41 |
|---|---|---|
| MLX fp16 vs itself with starting noise changed by 1e-4 | 0.18 / 0.16 | 3.0e-3 / 1.9e-3 |
| MLX fp32 vs MLX fp16 | 0.18 / 0.17 | 3.4e-3 / 1.9e-3 |
| MLX fp32 vs torch fp16 (the reference) | 0.20 / 0.18 | 4.0e-3 / 2.0e-3 |
| Torch fp16 vs MLX fp16 | 0.21 / 0.19 | 5.0e-3 / 2.2e-3 |

The reference is therefore one of several equally valid results, and a port cannot be expected to
land on it. The extra part on input 10 also appears in the MLX fp32 and changed-noise runs; the
fp16 reference is the one without it. Only these two inputs were checked this way.

### Grid fix: thin parts were cut off (input 41, 2026-12-23)

Our grid dropped the tip of input 41 in every run, whatever the noise or precision, while
upstream's grid kept it on the same latents. The tip is thinner than the spacing of the 65³
lattice, so no lattice point near it noticed a surface, and later levels refined only cells already
marked. Each level now follows the surface: every cell it crosses gets all its corners evaluated.

| Input 41, same MLX latents | Before | After |
|---|---|---|
| Coarse mesh, top in y (upstream's grid: 0.931) | 0.798 | 0.932 |
| Coarse mesh, max distance from upstream's grid | 0.132 | 0.005 |
| Field queries | 4.69M | 4.70M |
| Final 1024 mesh, shift from the reference | 0.029 | 0.002 |
| Final 1024 mesh, Chamfer-L1 / F@0.005, raw | 9.2e-3 / 0.374 | 2.0e-3 / 0.934 |
| Final 1024 mesh, Chamfer-L1 / F@0.005, aligned | 2.0e-3 / 0.939 | 1.8e-3 / 0.945 |

Input 10 has the same face count and score as before. The other 18 inputs were not rerun. A
separate part that falls between all the lattice points can still be missed.

## Direct3D-V3-1.1 weights (2026-12-28)

[1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) retrains every stage with 22 blocks
instead of 17 and decoder width 4 instead of 8. Both stages load with no code change (664 tensors,
one to one). The reference is the vendored original code in fp32 on the 1.1 weights, with the same
coarse meshes, noise and 150k token limit as above. Final 1024 mesh, by precision:

| Run | Input 2, Chamfer-L1 / F@0.005 | Input 41, Chamfer-L1 / F@0.005 |
|---|---|---|
| MLX fp32 | 1.2e-7 / 1.0000 | not run |
| MLX bf16 | 8.9e-4 / 0.976 | 5.2e-4 / 0.999 |
| MLX fp16, decoder in fp32 (experiment, not in the package) | 7.8e-4 / 0.980 | 4.9e-4 / 0.998 |
| MLX fp16 | not run | **fails: overflow** |

**The port is correct on 1.1.** In fp32 it lands on the reference mesh, with the same tokens.
Single denoiser calls at 1024 (t = 0, 0.4, 0.8) agree to 7e-7 relative or better.

**1.1 does not fit in fp16.** On input 41, at step 11 of 15 in the 512 stage, two values in the
decoder's last residual reach 68,133, past fp16's 65,504; the NaNs then spread. The original torch
model gives two non-finite values on the same input in fp16 and none in bf16. Upstream's
`model_index.json` sets `inference_dtype: bfloat16`, and `generate`, the CLI and `convert` follow it
unless a precision is given. A stage that overflows now stops at that step with a `NonFiniteError`
naming the stage and precision; before, it ran on and failed with "no surface".

### All 20 inputs, MLX bf16

| Input | 512 Chamfer | 1024 tokens MLX / ref | 1024 faces MLX / ref | 1024 Chamfer | 1024 F@0.005 | 1024 max distance | Run min MLX / ref | Peak MLX GB |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.3e-04 | 61,860 / 61,963 | 7.30M / 7.33M | 5.8e-04 | 0.9991 | 1.2e-02 | 22.3 / 33.8 | 10.5 |
| 2 | 1.3e-04 | 61,638 / 61,272 | 11.35M / 11.43M | 8.9e-04 | 0.9764 | 3.9e-02 | 25.6 / 37.8 | 11.5 |
| 6 | 1.3e-04 | 56,500 / 56,369 | 7.80M / 7.78M | 5.7e-04 | 0.9989 | 9.3e-03 | 23.9 / 35.7 | 10.0 |
| 10 | 1.7e-04 | 52,525 / 52,700 | 6.36M / 6.26M | 6.6e-04 | 0.9958 | 1.3e-02 | 20.4 / 30.4 | 9.5 |
| 11 | 1.2e-04 | 82,111 / 82,119 | 10.72M / 10.71M | 5.7e-04 | 0.9982 | 1.4e-02 | 33.7 / 50.1 | 12.4 |
| 16 | 1.5e-04 | 59,689 / 59,562 | 9.19M / 8.83M | 6.7e-04 | 0.9981 | 9.9e-03 | 26.3 / 39.2 | 10.1 |
| 20 | 1.4e-04 | 70,066 / 69,977 | 9.18M / 8.98M | 5.6e-04 | 0.9981 | 1.2e-02 | 26.7 / 39.7 | 11.3 |
| 30 | 1.3e-04 | 39,605 / 39,561 | 5.11M / 5.10M | 6.0e-04 | 0.9990 | 1.1e-02 | 14.6 / 21.4 | 8.5 |
| 41 | 1.1e-04 | 44,404 / 44,154 | 6.43M / 6.50M | 5.2e-04 | 0.9989 | 1.2e-02 | 16.7 / 24.6 | 8.9 |
| 42 | 1.2e-04 | 77,402 / 77,171 | 9.41M / 9.06M | 4.6e-04 | 0.9999 | 7.0e-03 | 29.9 / 45.0 | 12.0 |
| 43 | 1.3e-04 | 52,251 / 52,421 | 6.50M / 6.48M | 5.4e-04 | 0.9988 | 2.4e-02 | 21.7 / 32.3 | 9.5 |
| 44 | 1.2e-04 | 70,148 / 70,162 | 8.71M / 8.41M | 4.8e-04 | 0.9965 | 1.0e-02 | 29.5 / 44.2 | 11.1 |
| 68 | 1.4e-04 | 54,125 / 54,506 | 6.88M / 6.88M | 6.5e-04 | 0.9975 | 2.3e-02 | 22.4 / 33.5 | 9.8 |
| 78 | 1.3e-04 | 34,009 / 33,981 | 4.96M / 4.94M | 6.4e-04 | 0.9983 | 9.4e-03 | 12.7 / 18.7 | 8.3 |
| 79 | 1.4e-04 | 57,797 / 57,503 | 7.73M / 7.70M | 6.6e-04 | 0.9970 | 1.1e-02 | 22.7 / 33.5 | 10.0 |
| 80 | 1.2e-04 | 53,579 / 53,557 | 6.26M / 6.22M | 4.6e-04 | 0.9996 | 9.5e-03 | 20.9 / 30.8 | 9.8 |
| 81 | 9.9e-05 | 49,281 / 49,177 | 6.02M / 6.00M | 4.4e-04 | 0.9997 | 9.2e-03 | 17.6 / 25.8 | 10.1 |
| 88 | 1.5e-04 | 74,865 / 74,964 | 9.55M / 9.49M | 7.9e-04 | 0.9981 | 1.3e-02 | 28.3 / 42.3 | 12.9 |
| 89 | 1.5e-04 | 35,793 / 37,241 | 3.95M / 3.89M | 6.5e-04 | 0.9995 | 8.8e-03 | 12.2 / 18.7 | 8.1 |
| 90 | 1.3e-04 | 35,896 / 35,781 | 4.58M / 4.51M | 6.1e-04 | 0.9993 | 8.4e-03 | 12.9 / 18.8 | 8.0 |

**Bar met on all 20** (Chamfer-L1 ≤ 1e-3, F ≥ 0.95). 1024 Chamfer-L1: mean 6.0e-4, worst 8.9e-4.
F@0.005: mean 0.9970, worst 0.9764 (both input 2); the other 19 are at 0.9958 or better. As with
fp16 on 1.0, rounding in the 512 stage changes the 1024 token set and with it the noise each token
gets, so these numbers mostly measure sampling variation. bf16 keeps three fewer mantissa bits than
fp16: the 512 Chamfer is about 10× that of fp16 on 1.0, though every 512 token set is still exact.

Two inputs stood out and were checked:

- **Input 2** has the lowest F. Of the points more than 0.005 from the other mesh, 83% lie on
  triangles with an edge over 0.01, made by hole filling. These cover 5% of the surface, and
  a small change in a hole's rim moves the whole patch. On the rest of the surface 0.4 to 0.6% of
  points are that far off.
- **Input 89** has 1,448 fewer 1024 tokens than the reference (the others differ by at most 381).
  Of the tokens only the reference has, 83% are in one slice of the patch grid: a flat face
  lies on a patch boundary, and a sub-voxel shift moves it across. Its mesh still scores F 0.9995.

**Speed.** bf16 MLX is 1.5× faster than the torch MPS fp32 reference end to end: 12 to 34 min per
input, mean 22. Peak MLX memory 8.0–12.9 GB.

Not covered: the 1.1 1536 stage and the albedo texture model.

### Upstream's hole limit and 180k tokens (2026-12-28)

Upstream's GitHub code (`9e5dbb7`, 2026-12-25) leaves a hole open if closing it needs an edge over
0.30 (the mesh cube has side 1), and raises the default token limit from 150k to 180k. This port now
does both. The vendored reference is the older code, which does neither, so `parity_run.py` turns
the limit off and uses the reference's token limit. Every table in this file was made that way.

**Checked against upstream's own code.** Its loop walk and fill kernel (`fillhole.cpp`,
`fillhole_kernel.cu`) compile as plain C++ once the CUDA keywords are stubbed out. On the 20 reference
1024 SDFs of 1.1, `core/holes.py` returns exactly the same triangles, with and without the limit.
Built with fused multiply-adds, as a GPU may run it, the kernel often picks other triangles but fills
the same holes.

**What it changes here.** Of the 160 saved meshes (1.0 and 1.1, ours and the reference, 512 and
1024), only the two of input 2 on 1.1 at 1024 have a filled edge over 0.30. Applying the limit to
both shows how it acts near the threshold: the reference's largest hole (rim of 2,402 vertices)
stays open, while ours (2,613) still closes, with edges up to 0.2994. Input 2 then scores Chamfer-L1
1.1e-3 and F 0.980 instead of 8.9e-4 and 0.976, so its Chamfer goes just over the 1e-3 bar. The
20-input mean becomes 6.1e-4.

**The token limit** matters only above 150k tokens. The 20 inputs need at most 82k at 1024, so their
results don't change; the 1536 stage can need more. Input 11's 1.0 mesh takes 187,931 tokens at 1536
and is shrunk to 176,802 to fit 180k (149,075 to fit 150k). One denoiser call at that size, 1.0
weights in fp16 on the M4 Pro, took 204 s and peaked at 20.3 GB. A full 1536 stage makes 27 calls,
so expect about 1.5 hours; no run that large has been done. `--max-tokens` lowers the limit.

### The 1536 stage on one input (2026-12-28)

Input 41 (a sailing ship), 1.0 weights, full 512 → 1024 → 1536 cascade with the reference's noise
replayed; fp16 MLX against the fp32 torch reference, hole limit off.

| Stage | Tokens (ours / reference) | Chamfer-L1 | F@0.005 |
|---|---|---|---|
| 512 | 9,695 / 9,695 | 8.7e-6 | 1.0000 |
| 1024 | 43,585 / 43,602 | 4.7e-4 | 0.9989 |
| 1536 | 102,325 / 102,037 | 9.8e-4 | 0.9972 |

At 1536 this is just inside the bar set for 1024 (Chamfer-L1 ≤ 1e-3, F ≥ 0.95). One input does not
show that others would be. Side by side, the two meshes show the same object with the same large
shapes; small details such as ropes and carvings differ. Both have faint straight seams on smooth
surfaces.

**A small offset.** Our 1536 mesh sits (0.0009, 0.0007, 0.0008) from the reference, a little over
one voxel, though the 1024 meshes line up to 1e-5. The cause is the cascade's recentring: the
bounding boxes of the two 1024 meshes differ slightly at their thin tips. Applying only that
recentring to the 1024 meshes gives (0.0009, 0.0007, 0.0008) too. With the offset removed, the 1536
Chamfer-L1 is 7.4e-4 and F 0.9975.

**Cost on the M4 Pro.** The refine took 62 min, 49 of them in the 1536 stage, and peaked at 15.7 GB.
The reference took 112 min, but other work ran on the Mac during part of it, so that is not a clean
speed comparison.

### Metric fix: large triangles

The first 1.1 scores showed about 4% of input 2's surface differing, even in fp32. The cause was
`point_to_mesh`, which looks for the nearest triangle by centroid. That misses the large triangles
hole filling creates (edges up to 0.35 there, against 0.001), and the reference mesh scored 3.1e-4
against itself. Large triangles are now split before the search, and it scores 1.1e-7. All six 1.0
inputs with large triangles in any saved mesh were rescored in every 20-input table: only input
20's F changed at the digits shown (0.9978 to 0.9979). The fp32 table for input 2 was updated too.
