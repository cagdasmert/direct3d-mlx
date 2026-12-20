"""Run the original Direct3D-V3 code on a Mac (CPU/MPS) and dump everything parity tests need.

Mac-only reference (docs/decisions.md D1): upstream code from `reference/upstream` runs unmodified;
only `flash_attn`, `cudavoxelize` and `fillhole_cpp` are replaced by `reference/shims`.

Per input it writes `<out>/<name>.npz` and `<out>/<name>.json`:
- `stage{S}/coords` int32 `[T, 4]`, `stage{S}/context` `[1, N, 5120]`,
  `stage{S}/sdf` `[T, 512]`, `stage{S}/vertices`, `stage{S}/faces` (mesh before simplification);
- with `--dump-blocks`: the first denoiser call of the first stage, i.e. its inputs
  (`blocks/in.latents`, `blocks/in.t`, `blocks/in.cond`), `blocks/x_embedder`, `blocks/t_embedder`,
  `blocks/block{i}` and `blocks/decoder` outputs.

Noise: upstream draws noise from a device generator. Here every `torch.randn` inside the sampler is
drawn on CPU from `torch.Generator().manual_seed(seed + stage)` instead, in the same order (initial
latents, then one draw per step), so a parity test can regenerate it from the seed alone.

Run: uv run --group reference python reference/dump_reference.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "shims"), str(HERE / "upstream")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from direct3d.models import checkpoint as upstream_checkpoint  # noqa: E402
from direct3d.models.image_encoder import DINOv3FeatureExtractor  # noqa: E402
from direct3d.schedulers import x0_prediction_sampler  # noqa: E402
from direct3d.utils.image import prepare_image  # noqa: E402
from direct3d.utils.mesh import load_coarse  # noqa: E402
from direct3d.utils.sparse_mc import sparse_mc_infer  # noqa: E402
from direct3d.utils.voxelization import mesh_patches  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from PIL import Image  # noqa: E402

UPSTREAM_REVISION = (HERE / "upstream" / "SOURCE.md").read_text().split("revision ")[1].split()[0]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_file(model: str, name: str) -> Path:
    local = Path(model).expanduser()
    return local / name if local.is_dir() else Path(hf_hub_download(model, name))


class SeededTorch(SimpleNamespace):
    """Proxy for the sampler's `torch` module: `randn` comes from a CPU generator we control."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self._gen = torch.Generator().manual_seed(seed)
        self.draws: list[tuple[int, ...]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def randn(self, *size: Any, device: Any = None, dtype: Any = None, **_: Any) -> torch.Tensor:
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], tuple | list) else size
        self.draws.append(tuple(int(s) for s in shape))
        out = torch.randn(shape, generator=self._gen, dtype=torch.float32)
        return out.to(device=device, dtype=dtype or torch.float32)


class BlockRecorder:
    """Capture inputs/outputs of the first forward call of a SparseDiT."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.tensors: dict[str, np.ndarray] = {}
        self._handles = [
            model.register_forward_pre_hook(self._model_in, with_kwargs=True),
            model.x_embedder.register_forward_hook(self._out("x_embedder")),
            model.t_embedder.register_forward_hook(self._out("t_embedder")),
            model.decoder.register_forward_hook(self._out("decoder")),
        ]
        for i, block in enumerate(model.blocks):
            self._handles.append(block.register_forward_hook(self._out(f"block{i}")))

    def _save(self, key: str, value: torch.Tensor) -> None:
        if f"blocks/{key}" not in self.tensors:
            self.tensors[f"blocks/{key}"] = value.detach().float().cpu().numpy()

    def _model_in(self, _m: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        x, index, _layout, t, cond = args[:5]
        self._save("in.latents", x)
        self._save("in.index", index)
        self._save("in.t", t)
        self._save("in.cond", cond)

    def _out(self, key: str) -> Any:
        def hook(_m: Any, _args: Any, output: torch.Tensor) -> None:
            self._save(key, output)

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    dtype = DTYPES[args.dtype]
    name = args.name or args.image.stem
    args.out.mkdir(parents=True, exist_ok=True)

    rgba = Image.open(args.image)
    if rgba.mode != "RGBA":
        raise SystemExit(f"{args.image} is not RGBA; cut the background out first.")
    pixels = prepare_image(rgba)
    mesh = load_coarse(args.coarse)
    vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.tensor(mesh.faces, dtype=torch.int32, device=device)

    encoder = DINOv3FeatureExtractor(args.encoder, dtype=dtype).to(device)
    out: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "name": name,
        "image": str(args.image),
        "image_sha256": sha256(args.image),
        "coarse": str(args.coarse),
        "coarse_sha256": sha256(args.coarse),
        "model": args.model,
        "encoder": args.encoder,
        "upstream_revision": UPSTREAM_REVISION,
        "device": str(device),
        "dtype": args.dtype,
        "torch": torch.__version__,
        "seed": args.seed,
        "noise": "torch CPU Generator(seed + stage); draws: initial latents, then one per step",
        "max_tokens": args.max_tokens,
        "stages": {},
    }

    for stage in (s for s in (512, 1024, 1536) if s <= args.resolution):
        config = json.loads(
            model_file(args.model, f"shape_transformers_{stage}/config.json").read_text()
        )
        sampling = dict(config["sampling"])
        if args.steps:
            sampling["steps"] = args.steps
        denoiser = upstream_checkpoint.load_denoiser(
            model_file(args.model, f"shape_transformers_{stage}/model.safetensors"),
            config["denoiser"],
            dtype,
        ).to(device)
        patch = config["denoiser"]["patch_size"]

        t0 = time.perf_counter()
        coords = mesh_patches(vertices, faces, stage, patch, args.max_tokens)
        t_vox = time.perf_counter() - t0

        t0 = time.perf_counter()
        with torch.inference_mode():
            context = encoder(pixels, config["image_size"])
        sync(device)
        t_enc = time.perf_counter() - t0

        recorder = BlockRecorder(denoiser) if args.dump_blocks and not meta["stages"] else None
        proxy = SeededTorch(args.seed + stage)
        x0_prediction_sampler.torch = proxy
        try:
            t0 = time.perf_counter()
            sdf = x0_prediction_sampler.sample_x0(
                denoiser,
                coords.int(),
                context,
                None,
                patch_size=patch,
                resolution=stage,
                **sampling,
            )
            sync(device)
            t_sample = time.perf_counter() - t0
        finally:
            x0_prediction_sampler.torch = torch
            if recorder is not None:
                recorder.close()
                out.update(recorder.tensors)

        t0 = time.perf_counter()
        threshold = config["mc_threshold"]
        vertices, faces = sparse_mc_infer(
            sdf.float().cpu(), coords[:, 1:].cpu(), stage, patch, mc_threshold=threshold
        )
        t_mc = time.perf_counter() - t0

        key = f"stage{stage}"
        out[f"{key}/coords"] = coords.cpu().numpy().astype(np.int32)
        out[f"{key}/context"] = context.float().cpu().numpy()
        out[f"{key}/sdf"] = sdf.float().cpu().numpy()
        out[f"{key}/vertices"] = vertices.numpy()
        out[f"{key}/faces"] = faces.numpy().astype(np.int32)
        meta["stages"][str(stage)] = {
            "tokens": len(coords),
            "sampling": sampling,
            "mc_threshold": threshold,
            "noise_draws": proxy.draws,
            "faces": int(len(faces)),
            "seconds": {"voxelize": t_vox, "encode": t_enc, "sample": t_sample, "mc": t_mc},
        }
        vertices = vertices.to(device)
        faces = faces.to(device=device, dtype=torch.int32)
        del denoiser
        if device.type == "mps":
            torch.mps.empty_cache()

    np.savez(args.out / f"{name}.npz", **out)
    (args.out / f"{name}.json").write_text(json.dumps(meta, indent=2))
    trimesh.Trimesh(out[f"{key}/vertices"], out[f"{key}/faces"], process=False).export(
        args.out / f"{name}.glb"
    )
    print(
        json.dumps({k: v["seconds"] | {"tokens": v["tokens"]} for k, v in meta["stages"].items()})
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--image", type=Path, required=True, help="RGBA cutout")
    p.add_argument("--coarse", type=Path, required=True, help="aligned coarse mesh (obj/glb/ply)")
    p.add_argument("--out", type=Path, default=HERE / "out")
    p.add_argument("--name", default=None)
    p.add_argument("--model", default="wushuang98/Direct3D-V3", help="repo id or local dir")
    p.add_argument("--encoder", default="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    p.add_argument("--resolution", type=int, default=1024, choices=(512, 1024, 1536))
    p.add_argument("--max-tokens", type=int, default=150_000)
    p.add_argument("--steps", type=int, default=0, help="override steps (0 = config)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--dtype", default="fp32", choices=tuple(DTYPES))
    p.add_argument("--dump-blocks", action="store_true")
    run(p.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
