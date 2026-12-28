"""M3 parity: run the MLX cascade on the reference inputs and compare meshes with the dumps.

Replays each reference's noise (torch CPU `Generator(seed + stage)`, initial latents then one
draw per step), so differences come from the port and its dtype alone. Per stage it compares
the mesh before simplification with `stage{S}/vertices`, `stage{S}/faces`: Chamfer-L1 (mean of
both directions' mean nearest distance) and F-score at 0.005, from area-weighted surface
samples, in the shared [-0.5, 0.5]³ frame.

Distances are point-to-triangle (`point_to_mesh`), so identical meshes score 0 instead of the
point-sampling floor (~1e-3 at 500k samples point-to-point).

Writes `<out>/<id>.npz` (meshes per stage) and `<out>/<id>.json` (metrics, timings, memory);
skips ids whose JSON exists unless `--force`. `--rescore` recomputes the metrics of existing
outputs from their saved meshes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import resource
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from scipy.spatial import cKDTree

from direct3d_mlx.io.images import read_rgba
from direct3d_mlx.io.meshio import read_mesh
from direct3d_mlx.pipeline import generate, load_image_encoder

ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}


def modelctl_path(repo: str) -> Path:
    out = subprocess.run(["modelctl", "path", repo], capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def torch_noise(seed: int):  # noqa: ANN201
    def factory(stage: int, shape: tuple[int, ...]) -> Iterator[mx.array]:
        gen = torch.Generator().manual_seed(seed + stage)
        while True:
            yield mx.array(torch.randn(shape, generator=gen, dtype=torch.float32).numpy())

    return factory


def surface_samples(v: np.ndarray, f: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tri = v[f].astype(np.float64)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(f), size=n, p=area / area.sum())
    u, w = rng.random((2, n))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    t = tri[pick]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + w[:, None] * (t[:, 2] - t[:, 0])


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest points on triangles `abc` to points `p` (all `[..., 3]`; Ericson, RTCD 5.1.5)."""

    def dot(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.einsum("...i,...i->...", x, y)[..., None]

    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = (
        dot(ab, ap),
        dot(ac, ap),
        dot(ab, bp),
        dot(ac, bp),
        dot(ab, cp),
        dot(ac, cp),
    )
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        out = a + ab * (vb / denom) + ac * (vc / denom)  # inside the face
        bc_w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out = np.where((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * bc_w, out)
        out = np.where((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / (d2 - d6)), out)
        out = np.where((d6 >= 0) & (d5 <= d6), c, out)
        out = np.where((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / (d1 - d3)), out)
        out = np.where((d3 >= 0) & (d4 <= d3), b, out)
        out = np.where((d1 <= 0) & (d2 <= 0), a, out)
    bad = ~np.isfinite(out).all(-1)  # degenerate triangles: fall back to the nearest corner
    if bad.any():
        p, a, b, c = (np.broadcast_to(x, out.shape) for x in (p, a, b, c))
        corners = np.stack([a[bad], b[bad], c[bad]], -2)
        pick = np.linalg.norm(corners - p[bad][..., None, :], axis=-1).argmin(-1)
        out[bad] = np.take_along_axis(corners, pick[..., None, None], -2)[..., 0, :]
    return out


def split_large(tri: np.ndarray, *, factor: float = 2.0) -> np.ndarray:
    """Bisect triangles `[F, 3, 3]` until no edge exceeds `factor` times the median longest edge.

    The pieces cover the same surface. Hole filling makes triangles hundreds of times larger than
    marching cubes does, and `point_to_mesh` finds candidates by centroid.
    """
    limit = factor * float(np.median(np.linalg.norm(tri - np.roll(tri, -1, 1), axis=-1).max(1)))
    done = []
    while len(tri):
        edge = np.linalg.norm(tri - np.roll(tri, -1, 1), axis=-1)  # corner i to corner i + 1
        large = edge.max(1) > limit
        done.append(tri[~large])
        tri, i = tri[large], edge[large].argmax(1)
        rows = np.arange(len(tri))
        a, b, c = (tri[rows, (i + k) % 3] for k in range(3))
        mid = (a + b) / 2
        tri = np.concatenate([np.stack([a, mid, c], 1), np.stack([mid, b, c], 1)])
    return np.concatenate(done)


def point_to_mesh(
    points: np.ndarray, v: np.ndarray, f: np.ndarray, *, k: int = 16, chunk: int = 100_000
) -> np.ndarray:
    """Distance from each point to the nearest of the `k` triangles with the closest centroids.

    Exact when the nearest triangle is among those candidates, which holds for small, even
    triangles; otherwise an upper bound. Larger ones (filled holes) are split first.
    """
    tri = split_large(v[f].astype(np.float64))
    tree = cKDTree(tri.mean(1))
    out = np.empty(len(points))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        _, idx = tree.query(p, k=k, workers=-1)
        t = tri[idx]  # [n, k, 3, 3]
        q = closest_on_triangles(p[:, None], t[:, :, 0], t[:, :, 1], t[:, :, 2])
        out[start : start + chunk] = np.linalg.norm(q - p[:, None], axis=-1).min(1)
    return out


def compare(
    v: np.ndarray, f: np.ndarray, rv: np.ndarray, rf: np.ndarray, *, n: int, tau: float
) -> dict[str, float]:
    """Chamfer-L1 and F-score from point-to-surface distances of `n` samples per side."""
    if len(f) == len(rf) and np.array_equal(f, rf) and np.allclose(v, rv, atol=1e-6):
        return {"chamfer_l1": 0.0, "f_score": 1.0, "precision": 1.0, "recall": 1.0}
    d_ours = point_to_mesh(surface_samples(v, f, n, 0), rv, rf)
    d_ref = point_to_mesh(surface_samples(rv, rf, n, 1), v, f)
    p, r = float((d_ours < tau).mean()), float((d_ref < tau).mean())
    return {
        "chamfer_l1": float((d_ours.mean() + d_ref.mean()) / 2),
        "f_score": 2 * p * r / (p + r) if p + r else 0.0,
        "precision": p,
        "recall": r,
        "max_distance": float(max(d_ours.max(), d_ref.max())),
    }


def translation(
    v: np.ndarray, f: np.ndarray, rv: np.ndarray, rf: np.ndarray, *, n: int = 200_000,
    trim: float = 0.01,
) -> np.ndarray:  # fmt: skip
    """Translation-only ICP: the shift that best moves mesh `v, f` onto `rv, rf`. Pairs further
    apart than `trim` are left out, so a part present in only one mesh cannot pull the shift.

    Such a part does move the bounding box the cascade centres on, by more than `trim` if it is
    large. So the ICP starts from the best of 27 shifts: per axis none, or lining up either end
    of the two bounding boxes."""
    a, tree = surface_samples(v, f, n, 2), cKDTree(surface_samples(rv, rf, n, 3))
    ends = np.stack([np.zeros(3), rv.min(0) - v.min(0), rv.max(0) - v.max(0)]).astype(np.float64)
    starts = [ends[list(pick), [0, 1, 2]] for pick in itertools.product(range(3), repeat=3)]
    few = a[:: max(1, n // 10_000)]
    t = min(starts, key=lambda s: np.minimum(tree.query(few + s, workers=-1)[0], trim).mean())
    for _ in range(20):
        d, i = tree.query(a + t, workers=-1)
        keep = d < trim
        step = (tree.data[i[keep]] - a[keep]).mean(0) - t
        t += step
        if np.abs(step).max() < 1e-6:
            break
    return t


def compare_both(
    v: np.ndarray, f: np.ndarray, rv: np.ndarray, rf: np.ndarray, *, n: int, tau: float
) -> dict:
    """`compare` as is, plus after removing the translation (the cascade centres each stage on
    its input's bounding box, so a different outer extent shifts the whole next stage)."""
    raw = compare(v, f, rv, rf, n=n, tau=tau)
    if raw["chamfer_l1"] == 0.0:
        return {**raw, "shift": [0.0, 0.0, 0.0], "aligned": raw}
    t = translation(v, f, rv, rf)
    aligned = compare((v + t).astype(np.float32), f, rv, rf, n=n, tau=tau)
    return {**raw, "shift": t.tolist(), "aligned": aligned}


def run_one(name: str, args: argparse.Namespace, encoder: object, model_dir: Path) -> dict:
    meta = json.loads((args.ref / f"{name}.json").read_text())
    ref = np.load(args.ref / f"{name}.npz")
    stages = tuple(int(s) for s in meta["stages"])
    coarse = args.coarse_dir / f"{name}.obj" if args.coarse_dir else ROOT / meta["coarse"]
    seed = meta["seed"] if args.seed is None else args.seed
    vertices, faces = read_mesh(coarse)
    t0 = time.perf_counter()
    result = generate(
        read_rgba(Path(meta["image"])),
        vertices,
        faces,
        model_dir=model_dir,
        encoder=encoder,  # type: ignore[arg-type]
        stages=stages,
        max_tokens=meta["max_tokens"],
        seed=seed,
        dtype=DTYPES[args.dtype],
        max_hole_edge=None,  # the vendored reference fills every hole
        noise=torch_noise(seed),
        on_step=lambda s, i, n: print(f"  {name} {s}: {i}/{n}", file=sys.stderr, flush=True),
    )
    total = time.perf_counter() - t0
    out: dict = {"name": name, "dtype": args.dtype, "coarse": str(coarse), "seed": seed,
                 "seconds_total": total, "stages": {}}  # fmt: skip
    arrays = {}
    for st in result.stages:
        key = f"stage{st.resolution}"
        rv, rf = ref[f"{key}/vertices"], ref[f"{key}/faces"]
        ref_tokens = meta["stages"][str(st.resolution)]["tokens"]
        out["stages"][str(st.resolution)] = {
            "tokens": st.tokens,
            "ref_tokens": ref_tokens,
            "faces": len(st.faces),
            "ref_faces": len(rf),
            "seconds": st.seconds,
            "ref_seconds": meta["stages"][str(st.resolution)]["seconds"],
            **compare_both(st.vertices, st.faces, rv, rf, n=args.samples, tau=args.tau),
        }
        arrays[f"{key}/vertices"], arrays[f"{key}/faces"] = st.vertices, st.faces.astype(np.int32)
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    out["peak_mlx_gb"] = mx.get_peak_memory() / 1e9
    np.savez(args.out / f"{name}.npz", **arrays)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ids", default=None, help="comma-separated (default: every reference)")
    p.add_argument("--ref", type=Path, default=ROOT / "reference/out/ref")
    p.add_argument("--out", type=Path, default=None, help="default reference/out/mlx/<dtype>")
    p.add_argument(
        "--model", type=Path, default=None,
        help="Direct3D-V3 snapshot dir (default: 1.0 from modelctl); pass --ref and --out made "
        "with the same weights",
    )  # fmt: skip
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    p.add_argument(
        "--seed", type=int, default=None,
        help="torch noise seed instead of the reference's (a sampling-variation baseline)",
    )  # fmt: skip
    p.add_argument(
        "--coarse-dir", type=Path, default=None,
        help="use <dir>/<id>.obj as the coarse mesh (e.g. MLX VecShape output) instead of the "
        "reference's; pass --out too",
    )  # fmt: skip
    p.add_argument("--samples", type=int, default=500_000)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--force", action="store_true")
    p.add_argument("--rescore", action="store_true", help="recompute metrics of saved outputs")
    args = p.parse_args(argv)
    args.out = args.out or ROOT / f"reference/out/mlx/{args.dtype}"
    args.out.mkdir(parents=True, exist_ok=True)
    ids = (
        args.ids.split(",")
        if args.ids
        else [e["id"] for e in json.loads((ROOT / "assets/test_inputs.json").read_text())["inputs"]]
    )
    if args.rescore:
        for name in map(str, ids):
            target = args.out / f"{name}.json"
            if not target.exists():
                continue
            result = json.loads(target.read_text())
            ours, ref = np.load(args.out / f"{name}.npz"), np.load(args.ref / f"{name}.npz")
            for stage, entry in result["stages"].items():
                key = f"stage{stage}"
                entry.update(compare_both(ours[f"{key}/vertices"], ours[f"{key}/faces"],
                                     ref[f"{key}/vertices"], ref[f"{key}/faces"],
                                     n=args.samples, tau=args.tau))  # fmt: skip
                c, fs, al = entry["chamfer_l1"], entry["f_score"], entry["aligned"]
                print(f"{name} {stage}: chamfer {c:.2e} F {fs:.6f}; aligned "
                      f"{al['chamfer_l1']:.2e} F {al['f_score']:.6f}", flush=True)  # fmt: skip
            target.write_text(json.dumps(result, indent=2))
        return 0
    model_dir = args.model or modelctl_path("wushuang98/Direct3D-V3")
    encoder = load_image_encoder(
        modelctl_path("facebook/dinov3-vith16plus-pretrain-lvd1689m"), dtype=DTYPES[args.dtype]
    )
    for name in map(str, ids):
        target = args.out / f"{name}.json"
        if target.exists() and not args.force:
            continue
        if not (args.ref / f"{name}.npz").exists():
            print(f"{name}: no reference, skipped", file=sys.stderr)
            continue
        mx.reset_peak_memory()
        result = run_one(name, args, encoder, model_dir)
        target.write_text(json.dumps(result, indent=2))
        last = result["stages"][max(result["stages"], key=int)]
        al, secs = last["aligned"], result["seconds_total"]
        print(f"{name}: chamfer {last['chamfer_l1']:.2e} F {last['f_score']:.4f}; aligned "
              f"{al['chamfer_l1']:.2e} F {al['f_score']:.4f}; {secs:.0f}s", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
