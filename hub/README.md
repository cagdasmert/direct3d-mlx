---
license: mit
library_name: mlx
pipeline_tag: image-to-3d
base_model: wushuang98/Direct3D-V3
tags:
- mlx
- apple-silicon
- 3d
- mesh-generation
- diffusion
---

# Direct3D-V3 for MLX

This is an MLX port of [Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3), by Shuang Wu
and others at Nanjing University and DreamTech. It runs the 512, 1024 and 1536 SDF diffusion
stages on Apple silicon without CUDA, flash-attn or PyTorch. It is not affiliated with the
original authors.

The repo holds the three denoisers from `wushuang98/Direct3D-V3@eb07ea6`, cast to fp16 with no
other change: same file layout, same tensor names and the same configs. Loading these files in
fp16 gives exactly the weights you get by casting the fp32 originals when they load. Total size
is 7.5 GB.

- Paper: [Direct3D-V3: Latent-Free Diffusion Transformers in the Native Voxel Domain](https://arxiv.org/abs/2611.26511) (ACM TOG, SIGGRAPH Asia 2026)
- Original code: [DreamTechAI/Direct3D-V3](https://github.com/DreamTechAI/Direct3D-V3)
- MLX code: [direct3d-mlx](https://github.com/cagdasmert/direct3d-mlx)

## What it does

Direct3D-V3 **refines** a mesh. You give it two inputs:

1. **An RGBA cutout**: the object with its background removed, as a PNG or WebP with alpha. The
   original authors recommend a surface normal map or a white clay render of the photo, keeping
   the same viewpoint, for finer detail.
2. **A coarse mesh aligned with that image** (OBJ, GLB or PLY). Upstream makes it with
   [VecShape](https://huggingface.co/wushuang98/VecShape), which the MLX code also runs: leave
   out `--coarse` and it makes the coarse mesh first. A mesh of your own works too. It is
   recentred and rescaled, so only its orientation has to match the image.

The output is a watertight mesh, simplified to 2M faces by default.

## Run it

```bash
pip install "git+https://github.com/cagdasmert/direct3d-mlx"
hf auth login   # DINOv3 is gated: accept its licence on the Hub first
direct3d-mlx cutout.png --coarse coarse.obj -o mesh.glb            # 512 → 1024
direct3d-mlx cutout.png --coarse coarse.obj -o mesh.glb --resolution 512
```

The first run downloads only the stages it needs from this repo, plus
[facebook/dinov3-vith16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m)
(the image encoder). **DINOv3 is not included here.** It is under Meta's DINOv3 licence, and you
have to request access to it on the Hub yourself.

Other options:

- `--dtype bf16`: runs in bf16 instead of fp16.
- `--dtype fp32` with `DIRECT3D_MODEL=wushuang98/Direct3D-V3`: runs in full fp32 from the
  original weights.
- `--max-tokens`: lowers the sparse token budget (default 180k).
- `--target-faces 0`: keeps every face.

Seeds draw MLX random numbers, so a given seed does not reproduce the original's mesh exactly.
The parity runs below replay the original's PyTorch noise instead.

## Parity

All 20 test inputs were run with the reference's noise replayed. Each stage's mesh is compared
with the reference mesh in the shared [-0.5, 0.5]³ frame. Chamfer-L1 uses point-to-triangle
distances from 500k samples per side; the F-score threshold is τ = 0.005.

| Run | Stage | Chamfer-L1 | F@0.005 |
|---|---|---|---|
| fp32, input 2 | 512 | 8.2e-9 | 1.000000 |
| fp32, input 2 | 1024 | 9.8e-9 | 1.000000 |
| fp16, 20 inputs | 512 | mean 1.1e-5 (worst 1.7e-5) | ≥ 0.9999 |
| fp16, 20 inputs | 1024 | mean 4.7e-4 (worst 5.8e-4) | mean 0.9993 (worst 0.9979) |

Most of the fp16 error at 1024 is not fp16 rounding. The fp16 512 mesh differs from the reference
by a tiny amount, and that adds or drops 3 to 62 of the 33k–81k tokens the 1024 stage gets. Each token's noise
then shifts to a different row, so part of the 1024 sample is drawn from different noise.
On input 2, giving the fp16 1024 stage the reference's 512 mesh (so the tokens match) scores
Chamfer-L1 5.4e-6 and F = 1.000000.
Per-block checks (fp32, every DiT block, the decoder, DINOv3, the sampler and marching cubes)
match to 2e-6 to 2e-4.

**About the reference.** The reference is the original PyTorch code run on a Mac. Its CUDA-only
pieces were replaced:

- flash-attn by PyTorch SDPA;
- the CUDA voxelizer and hole filler by the same NumPy ports this package uses.

The voxelizer port is checked by a brute-force triangle–voxel test, not against the CUDA original.
The hole filler gives the same triangles as the original code compiled for CPU. The coarse meshes come from VecShape
run the same way.

The 1536 stage was checked on one input (41), in fp16: Chamfer-L1 9.8e-4, F@0.005 0.9972. That
refine took 62 min and peaked at 15.7 GB.

Full tables: [docs/parity.md](https://github.com/cagdasmert/direct3d-mlx/blob/main/docs/parity.md).

## Speed and memory

Measured on an M4 Pro with 48 GB, in fp16, over the 20 test inputs at 33k to 81k tokens:

| | MLX fp16 | PyTorch on MPS (shimmed original) |
|---|---|---|
| 512 → 1024 run | 17.9 min on average (9.2–26.4) | 29.1 min on average |
| One denoiser call at 512 / 1024 | 4.8 s / 38.4 s | n/a |
| Peak memory | 8.1–13.8 GB | n/a |

Only one stage is held in memory at a time. Other Macs have not been tested.

## Licences

- These weights and the MLX code: MIT, the same as the original. The original copyright notice
  is in `LICENSE`.
- DINOv3 (downloaded separately): Meta's DINOv3 licence.
- VecShape: MIT weights. Upstream's own VecShape code has two parts under the Tencent Hunyuan
  FlashVDM Community License (no rights in the EU, UK or South Korea); the MLX code does not use
  them.

## Maintenance

Maintained through June 2027: bug fixes, and updates if the original weights change. After that,
best effort.

## Citation

Please cite the original work:

```bibtex
@article{wu2026direct3dv3,
  title   = {Direct3D-V3: Latent-Free Diffusion Transformers in the Native Voxel Domain},
  author  = {Wu, Shuang and Qian, Jiachen and Lin, Youtian and Zhang, Feihu and Torr, Philip and Yao, Yao and Cao, Xun},
  journal = {ACM Transactions on Graphics},
  year    = {2026},
  doi     = {10.1145/3842524}
}
```
