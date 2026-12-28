# direct3d-mlx

Photo to detailed 3D mesh on Apple silicon: an MLX port of
[Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3) and its coarse-mesh stage
[VecShape](https://huggingface.co/wushuang98/VecShape). No PyTorch, CUDA or flash-attn at run
time. The code is MIT, like the original.

![Input cutout, VecShape coarse mesh and the refined 1024 mesh](assets/previews/pipeline.png)

*Example image 6 from the Direct3D-V3 repository (MIT). The coarse and refined meshes were made
by this port in fp16; the refined mesh is shown before simplification.*

## How it works

1. **VecShape** turns an RGBA cutout into a coarse mesh: DINOv2-L image features, a 3.8B vecset
   diffusion transformer (50 steps), a VAE decoder and a surface grid.
2. **Direct3D-V3** refines it: the coarse mesh is voxelised into sparse patches near its
   surface, and a sparse diffusion transformer conditioned on DINOv3 features denoises a signed
   distance field per patch, at 512³ and then 1024³ (1536³ is optional, and checked on one image).
   Sparse marching cubes and hole filling give the final mesh. As upstream does, very large holes
   (needing an edge over 0.30 of the unit cube) are left open.

## Install

Python 3.12 on an Apple silicon Mac:

```bash
git clone https://github.com/cagdasmert/direct3d-mlx.git && cd direct3d-mlx
uv sync
```

The models download from the Hugging Face Hub on first use, about 30 GB in all.
**DINOv3 is gated:** accept its licence at
[facebook/dinov3-vith16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m),
then run `hf auth login`.

## Use

The input is an RGBA image with the background already removed (any background remover works).

```bash
# photo → mesh: VecShape coarse mesh, then the 512 → 1024 refine
uv run direct3d-mlx cutout.png -o mesh.glb

# keep the coarse mesh too, or refine a coarse mesh you already have
uv run direct3d-mlx cutout.png -o mesh.glb --save-coarse coarse.obj
uv run direct3d-mlx cutout.png -o mesh.glb --coarse coarse.obj

# only the coarse mesh
uv run direct3d-mlx coarse cutout.png -o coarse.obj
```

Useful options: `--resolution 512|1024|1536`, `--dtype fp16|bf16|fp32`, `--seed`, `--target-faces`
(default 2M, 0 keeps all), and `--model-dir`, `--encoder-dir`, `--vecshape-dir`, `--dinov2-dir` to
use local snapshots instead of the Hub. `--help` lists the rest. Without `--dtype`, the refine
runs in the precision its weights ask for (fp16 for Direct3D-V3) and VecShape in fp16. From
Python, `direct3d_mlx.coarse_mesh` and `direct3d_mlx.generate` do the same (see the package
docstring).

The newer [Direct3D-V3-1.1](https://huggingface.co/wushuang98/Direct3D-V3-1.1) weights also work:
set `DIRECT3D_MODEL=wushuang98/Direct3D-V3-1.1`. They need bf16, which is picked automatically.
On the same 20 test images at 1024, against the original on the 1.1 weights: Chamfer-L1 mean
6.0e-4, F@0.005 mean 0.9970, worst 0.9764. The 1.1 1536 stage and texture model are untested.

On an M4 Pro (48 GB), in fp16: about 10 min for the coarse mesh and 18 min for the 512 → 1024
refine. The refine peaks at 8–14 GB; one model is in memory at a time. `--resolution 1536` took
62 min and 16 GB for the refine on the one image tried; images with more surface take longer.

## How close is it to the original?

Measured against the original PyTorch code (see [docs/parity.md](docs/parity.md)):

- **Every block** (DINOv3, each transformer block, the decoder, DINOv2, the VecShape DiT and
  decoder) matches in fp32 to a relative error of 1e-6 to 3e-5.
- **The refine**, on 20 test images in fp16, 1024 output: Chamfer-L1 mean 4.7e-4, F@0.005 mean
  0.9993, worst 0.9979. Almost all of that difference is sampling, not rounding: with identical
  inputs to the 1024 stage, fp16 costs about 5e-6.
- **The coarse stage** uses dense attention and its own surface grid instead of two parts of
  upstream VecShape that are under a more restrictive licence (see Licences). The coarse mesh
  therefore differs from upstream's, and so does the final mesh: refined from our coarse mesh, the
  20 test images land a median Chamfer-L1 of 2.6e-3 from the original's 1024 meshes, against
  1.7e-3 when the original's own coarse mesh is refined with different noise. On the two images
  checked in detail, the two replacements move the coarse mesh by less than 1e-4. The rest comes
  from VecShape's sampling, which amplifies fp16 rounding: changing our own starting noise by
  0.01% moves the coarse mesh by 1.9e-3 and 3.0e-3, and the original's is 2.2e-3 and 5.0e-3 from
  ours. On two of the 20, one of the coarse meshes has a small part the other lacks, which
  displaces the whole final object by about 0.08 in a unit cube (Chamfer-L1 2.6e-2 and 3.7e-2
  before realigning). These 20-image figures predate a grid fix that restored a cut-off tip on a
  third image and took its score from 9.2e-3 to 2.0e-3.

Tested only on an M4 Pro with 48 GB.

## Code worth reusing

Each needs only numpy or MLX (plus the package's exception types, and `marching.py` its two
sibling modules):

- `core/windows.py`: sparse shifted-window attention without flash-attn.
- `core/voxelize.py`: the CUDA triangle-to-voxel separating-axis kernel, in numpy.
- `core/marching.py` and `core/holes.py`: sparse marching cubes and hole filling.
- `core/surface_grid.py`: narrow-band evaluation of an implicit field on a fine lattice
  (plus scikit-image for the final marching cubes).

[docs/ops.md](docs/ops.md) lists every CUDA operation of the original and what replaces it.

## Licences

- This code: MIT ([LICENSE](LICENSE)), as are the Direct3D-V3 and VecShape weights it loads.
- DINOv3: Meta's DINOv3 licence. DINOv2: Apache-2.0. Both are downloaded, not redistributed.
- Upstream VecShape's own code includes two parts under the Tencent Hunyuan FlashVDM Community
  License, which grants no rights in the EU, UK or South Korea. This port does not use them
  ([docs/decisions.md](docs/decisions.md), D4).
- `core/mc_cases.py` is the marching-cubes case table from scikit-image (BSD-3-Clause; notice in
  the file).

## Development

`uv run pytest` (fast tests), `uv run ruff check`, `uv run mypy src`. The reference harness
that produced the parity numbers is described in [docs/reference.md](docs/reference.md).
