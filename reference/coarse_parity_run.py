"""MLX VecShape coarse meshes against the reference coarse OBJs (reference/make_coarse.py).

Replays each reference's noise (torch CPU `Generator(seed)`, one `[1, 4096, 64]` draw), runs
`pipeline.coarse_mesh`, and compares the mesh with the reference OBJ. The MLX port uses dense
attention and its own surface grid (decisions D4), so this is a distance, not bit parity.

Upstream's mesh lives in a slightly shrunken frame: its final lattice has 505 points per axis
but it scales vertex indices by 1/513 ("nominal resolution"). Ours is mapped into that frame,
`x → -b + (x + b) * 504 / 513`, before comparing. The frame is absolute here (no bounding-box
centring), so the score is not shift-aligned.

    uv run --group reference python reference/coarse_parity_run.py --ids 2
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from parity_run import compare  # noqa: E402

from direct3d_mlx.io.images import read_rgba  # noqa: E402
from direct3d_mlx.io.meshio import read_mesh, write_mesh  # noqa: E402
from direct3d_mlx.pipeline import coarse_mesh, load_dinov2, load_vecshape  # noqa: E402

DTYPES = {"fp16": mx.float16, "fp32": mx.float32}


def modelctl_path(repo: str) -> Path:
    out = subprocess.run(["modelctl", "path", repo], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def to_upstream_frame(vertices: np.ndarray, bounds: float) -> np.ndarray:
    return (-bounds + (vertices.astype(np.float64) + bounds) * 504 / 513).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ids", default=None, help="comma-separated (default: every reference)")
    p.add_argument("--ref", type=Path, default=ROOT / "reference/out/coarse")
    p.add_argument("--out", type=Path, default=None, help="default …/out/mlx_coarse/<dtype>")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    p.add_argument("--samples", type=int, default=500_000)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    out_dir = args.out or ROOT / f"reference/out/mlx_coarse/{args.dtype}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = (
        args.ids.split(",")
        if args.ids
        else sorted(
            (f.name.removesuffix("_coarse.json") for f in args.ref.glob("*_coarse.json")), key=int
        )
    )
    dtype = DTYPES[args.dtype]
    models = load_vecshape(modelctl_path("wushuang98/VecShape"), dtype=dtype)
    encoder = load_dinov2(modelctl_path("facebook/dinov2-large"), dtype=dtype)
    bounds = float(models.mesh["bounds"])
    for name in ids:
        target = out_dir / f"{name}.json"
        if target.exists() and not args.force:
            continue
        meta = json.loads((args.ref / f"{name}_coarse.json").read_text())
        gen = torch.Generator().manual_seed(meta["seed"])
        shape = (1, meta["latents"], models.dit.config.latent_dim)
        latents = mx.array(torch.randn(shape, generator=gen, dtype=torch.float32).numpy())
        t0 = time.perf_counter()
        result = coarse_mesh(
            read_rgba(Path(meta["image"])), models=models, encoder=encoder, seed=meta["seed"],
            latents=latents, steps=meta["steps"],
            on_step=lambda i, n, tag=name: print(f"  {tag}: {i}/{n}", file=sys.stderr, flush=True),
        )  # fmt: skip
        total = time.perf_counter() - t0
        vertices = to_upstream_frame(result.vertices, bounds)
        write_mesh(out_dir / f"{name}.obj", vertices, result.faces)
        rv, rf = read_mesh(args.ref / meta["obj"])
        record = {
            "name": name, "dtype": args.dtype, "seconds_total": total,
            "seconds": result.seconds, "queries": result.queries,
            "faces": len(result.faces), "ref_faces": len(rf),
            "peak_mlx_gb": mx.get_peak_memory() / 1e9,
            "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
            **compare(vertices, result.faces, rv, rf, n=args.samples, tau=args.tau),
        }  # fmt: skip
        target.write_text(json.dumps(record, indent=2))
        c, f = record["chamfer_l1"], record["f_score"]
        print(f"{name}: chamfer {c:.2e} F {f:.4f} faces {len(result.faces)} in {total:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
