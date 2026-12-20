"""Make the coarse meshes Direct3D-V3 refines, by running the original VecShape code on a Mac.

VecShape (`reference/third_party/VecShape`, see the README there) runs unmodified. Only these
pieces are swapped at runtime, because its pipeline hardcodes CUDA:
- `flash_attn` → `reference/shims` (torch SDPA);
- `VecShapePipeline.to` → accepts `mps`/`cpu` instead of raising;
- the `torch` its pipeline module sees → a proxy that maps `torch.autocast("cuda", fp16)` to the
  chosen device and dtype, `torch.cuda.empty_cache()` to the MPS one, and draws the initial
  latents from a CPU `torch.Generator().manual_seed(seed)` so CPU and MPS runs start from the same
  noise. CUDA runs draw from a device generator, so results never bit-match a GPU run.

`--dtype fp16` matches upstream: DiT linear weights in fp16, everything under fp16 autocast.
`--dtype fp32` casts the DiT linears back to fp32 and turns autocast off (slower, ~14 GB more).

Per input it writes `<out>/<name>_coarse.obj` (what upstream's `generate_coarse_mesh` returns,
i.e. after `Mesh.clean()` without simplification) and `<out>/<name>_coarse.json` (provenance,
settings, timing). Existing outputs are skipped unless `--force`.

Run: uv run --group reference python reference/make_coarse.py --help
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
VECSHAPE_DIR = HERE / "third_party" / "VecShape"
if not (VECSHAPE_DIR / "vecshape").is_dir():
    raise SystemExit(f"No VecShape code in {VECSHAPE_DIR}; see reference/third_party/README.md")
sys.path[:0] = [str(HERE / "shims"), str(VECSHAPE_DIR)]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from vecshape import pipeline as vs_pipeline  # noqa: E402
from vecshape.pipeline import VecShapePipeline  # noqa: E402

DEFAULT_MODEL = "wushuang98/VecShape"
DEFAULT_ENCODER = "facebook/dinov2-large"
AUTOCAST = {"fp16": torch.float16, "fp32": None}
PHASES = ("encode", "sample", "decode", "field")  # order of upstream's `_active` blocks


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit(repo: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return out.stdout.strip() or "unknown"


def snapshot_revision(model: str) -> str | None:
    """The revision when `model` is a HF cache snapshot dir (as `modelctl path` returns)."""
    parts = Path(model).expanduser().parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts[:-1] else None


class DeviceTorch(SimpleNamespace):
    """What `vecshape.pipeline` sees as `torch`: CUDA calls redirected, latents seeded on CPU."""

    def __init__(self, device: torch.device, autocast_dtype: torch.dtype | None) -> None:
        super().__init__()
        self._device = device
        self._autocast_dtype = autocast_dtype
        self._gen = torch.Generator()
        self.draws: list[tuple[int, ...]] = []
        self.phases: dict[str, float] = {}
        empty = torch.mps.empty_cache if device.type == "mps" else (lambda: None)
        self.cuda = SimpleNamespace(empty_cache=empty)

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def seed(self, seed: int) -> None:
        self._gen.manual_seed(seed)
        self.draws.clear()
        self.phases.clear()

    @contextlib.contextmanager
    def autocast(self, _device_type: str, *_: Any, **kwargs: Any) -> Iterator[None]:
        """Upstream enters this once per phase (`_active`), so it also times the phases."""
        phase = PHASES[len(self.phases)] if len(self.phases) < len(PHASES) else "extra"
        print(f"  {phase} ...", file=sys.stderr, flush=True)
        if self._autocast_dtype is None:
            ctx = torch.autocast(self._device.type, enabled=False)
        else:
            kwargs.pop("dtype", None)
            ctx = torch.autocast(self._device.type, dtype=self._autocast_dtype, **kwargs)
        t0 = time.perf_counter()
        with ctx:
            yield
        sync(self._device)
        self.phases[phase] = round(time.perf_counter() - t0, 2)
        print(f"  {phase} done in {self.phases[phase]:.1f}s", file=sys.stderr, flush=True)

    def randn(self, *size: Any, device: Any = None, dtype: Any = None, **_: Any) -> torch.Tensor:
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], tuple | list) else size
        self.draws.append(tuple(int(s) for s in shape))
        out = torch.randn(shape, generator=self._gen, dtype=torch.float32)
        return out.to(device=device, dtype=dtype or torch.float32)


@contextlib.contextmanager
def patched(device: torch.device, autocast_dtype: torch.dtype | None) -> Iterator[DeviceTorch]:
    """Swap VecShape's CUDA-only spots for the duration of the block."""
    proxy = DeviceTorch(device, autocast_dtype)

    def to(self: VecShapePipeline, _requested: Any) -> VecShapePipeline:
        self.device = device  # upstream asks for "cuda" whenever its device is still "cpu"
        return self

    original_to = VecShapePipeline.to
    VecShapePipeline.to = to  # type: ignore[method-assign]
    vs_pipeline.torch = proxy
    try:
        yield proxy
    finally:
        VecShapePipeline.to = original_to  # type: ignore[method-assign]
        vs_pipeline.torch = torch


def load_pipeline(model: str, encoder: str, dtype: str) -> VecShapePipeline:
    pipe = VecShapePipeline.from_pretrained(model)
    pipe.vision = {**pipe.vision, "model": encoder}
    if AUTOCAST[dtype] is None:
        for module in pipe.dit.modules():
            if isinstance(module, torch.nn.Linear):
                module.float()
    return pipe


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3  # bytes on macOS


def make_one(
    pipe: VecShapePipeline,
    proxy: DeviceTorch,
    image: Path,
    name: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    with Image.open(image) as img:
        if img.mode != "RGBA":
            raise SystemExit(f"{image} is not RGBA; VecShape's background remover is not run here.")
        transparent = float((np.asarray(img.getchannel("A")) < 128).mean())
    if transparent < 0.05:
        print(
            f"  warning: {image.name} is {transparent:.0%} transparent; VecShape will model its "
            "background unless that is plain",
            file=sys.stderr,
        )
    proxy.seed(args.seed)
    t0 = time.perf_counter()
    mesh = pipe(
        image=str(image),
        num_latents=args.latents,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        seed=None,  # noise comes from the proxy's CPU generator instead
    )
    sync(proxy._device)
    seconds = time.perf_counter() - t0
    obj = args.out / f"{name}_coarse.obj"
    mesh.save_obj(obj)
    return {
        "name": name,
        "image": str(image),
        "image_sha256": sha256(image),
        "transparent_fraction": round(transparent, 3),
        "obj": obj.name,
        "obj_sha256": sha256(obj),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "bounds": [mesh.vertices.min(0).tolist(), mesh.vertices.max(0).tolist()],
        "seconds": round(seconds, 2),
        "phase_seconds": dict(proxy.phases),
        "peak_rss_gb": round(peak_rss_gb(), 2),
        "noise_draws": [list(d) for d in proxy.draws],
    }


def inputs(args: argparse.Namespace) -> list[tuple[Path, str]]:
    if args.image is not None:
        return [(args.image, args.name or args.image.stem)]
    manifest = json.loads(args.manifest.read_text())
    chosen = set(args.ids) if args.ids else None
    return [
        (args.images / item["rgb"], Path(item["rgb"]).stem)
        for item in manifest["inputs"]
        if chosen is None or item["id"] in chosen
    ]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="one RGBA image")
    src.add_argument("--manifest", type=Path, help="e.g. assets/test_inputs.json")
    p.add_argument("--images", type=Path, help="folder holding the manifest's images")
    p.add_argument("--ids", type=int, nargs="*", help="only these manifest ids")
    p.add_argument("--name", help="output name for --image (default: file stem)")
    p.add_argument("--out", type=Path, default=HERE / "out" / "coarse")
    p.add_argument("--model", default=DEFAULT_MODEL, help="repo id or local snapshot dir")
    p.add_argument("--encoder", default=DEFAULT_ENCODER, help="repo id or local snapshot dir")
    p.add_argument("--latents", type=int, help="default from model_index.json (4096)")
    p.add_argument("--steps", type=int, help="default from model_index.json (50)")
    p.add_argument("--guidance", type=float, help="default from model_index.json (5.0)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--dtype", choices=sorted(AUTOCAST), default="fp16")
    p.add_argument("--force", action="store_true", help="redo inputs that already have an OBJ")
    args = p.parse_args(argv)
    if args.manifest is not None and args.images is None:
        p.error("--manifest needs --images")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [
        (image, name)
        for image, name in inputs(args)
        if args.force or not (args.out / f"{name}_coarse.obj").exists()
    ]
    if not todo:
        print("nothing to do; all outputs exist (use --force to redo)")
        return
    device = torch.device(args.device)
    common = {
        "model": args.model,
        "model_revision": snapshot_revision(args.model),
        "encoder": args.encoder,
        "encoder_revision": snapshot_revision(args.encoder),
        "vecshape_commit": git_commit(VECSHAPE_DIR),
        "device": str(device),
        "dtype": args.dtype,
        "torch": torch.__version__,
        "seed": args.seed,
        "noise": "torch CPU Generator(seed); one draw: initial latents [1, num_latents, 64]",
    }
    t0 = time.perf_counter()
    pipe = load_pipeline(args.model, args.encoder, args.dtype)
    print(f"loaded VecShape in {time.perf_counter() - t0:.1f}s; {len(todo)} input(s)")
    settings = {
        "latents": args.latents or pipe.sampling["num_latents"],
        "steps": args.steps or pipe.sampling["steps"],
        "guidance": pipe.sampling["guidance_scale"] if args.guidance is None else args.guidance,
    }
    with patched(device, AUTOCAST[args.dtype]) as proxy:
        for image, name in todo:
            result = make_one(pipe, proxy, image, name, args)
            meta = {**common, **settings, **result}
            (args.out / f"{name}_coarse.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(
                f"{name}: {result['faces']} faces in {result['seconds']:.1f}s "
                f"(peak RSS {result['peak_rss_gb']:.1f} GB)"
            )


if __name__ == "__main__":
    main()
