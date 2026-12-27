"""Command line: `python -m direct3d_mlx cutout.png -o mesh.glb` (photo → mesh), the same with
`--coarse coarse.obj` (refine a given coarse mesh), `... coarse cutout.png -o coarse.obj`
(VecShape coarse mesh only) and `... convert SRC DST` (cast a Direct3D-V3 snapshot)."""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np

from direct3d_mlx.config import RESOLUTIONS, Settings
from direct3d_mlx.errors import Direct3DError
from direct3d_mlx.io.convert import convert_snapshot
from direct3d_mlx.io.hub import ENCODER_FILES, VECSHAPE_FILES, denoiser_files, snapshot
from direct3d_mlx.io.images import read_rgba
from direct3d_mlx.io.meshio import read_mesh, simplify, write_mesh
from direct3d_mlx.pipeline import (
    coarse_mesh,
    generate,
    load_dinov2,
    load_image_encoder,
    load_vecshape,
    model_dtype,
)
from direct3d_mlx.types import CoarseResult

DTYPES = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}
COMMANDS = """other commands:
  coarse   make only the coarse mesh:   direct3d_mlx coarse cutout.png -o coarse.obj
  convert  cast a Direct3D-V3 snapshot: direct3d_mlx convert SRC DST
Run `direct3d_mlx coarse --help` or `direct3d_mlx convert --help` for their options."""
log = logging.getLogger("direct3d_mlx")


def _add_coarse_options(p: argparse.ArgumentParser, *, prefix: str) -> None:
    """VecShape options; `prefix` is "" for the coarse command and "coarse-" for photo → mesh."""
    p.add_argument(
        f"--{prefix}steps", type=int,
        help="VecShape sampling steps (default: the model's, 50); far fewer can break the mesh",
    )  # fmt: skip
    p.add_argument(
        f"--{prefix}levels", type=int, default=3,
        help="refinements of the 65^3 VecShape field lattice; 3 gives 513^3, 2 is faster",
    )  # fmt: skip
    p.add_argument("--vecshape-dir", type=Path, help="local VecShape snapshot (else the Hub)")
    p.add_argument("--dinov2-dir", type=Path, help="local DINOv2-L snapshot (else the Hub)")


def _check_coarse_options(p: argparse.ArgumentParser, steps: int | None, levels: int) -> None:
    if (steps is not None and steps < 1) or levels < 0:
        p.error("VecShape steps must be >= 1 and levels >= 0")


def _make_coarse(
    rgba: np.ndarray,
    *,
    settings: Settings,
    dtype: mx.Dtype,
    seed: int,
    steps: int | None,
    levels: int,
    vecshape_dir: Path | None,
    dinov2_dir: Path | None,
) -> CoarseResult:
    """Run VecShape, then free its weights so the refine stages get the memory."""
    model_dir = vecshape_dir or snapshot(settings.vecshape_repo, VECSHAPE_FILES)
    encoder_dir = dinov2_dir or snapshot(settings.coarse_encoder_repo, ENCODER_FILES)
    models = load_vecshape(model_dir, dtype=dtype)
    encoder = load_dinov2(encoder_dir, dtype=dtype)
    result = coarse_mesh(
        rgba,
        models=models,
        encoder=encoder,
        seed=seed,
        steps=steps,
        levels=levels,
        on_step=lambda i, n: log.info("coarse: step %d/%d", i, n),
    )
    del models, encoder
    gc.collect()
    mx.clear_cache()
    times = ", ".join(f"{k} {s:.1f}s" for k, s in result.seconds.items())
    log.info("coarse: %d faces, %d field queries; %s", len(result.faces), result.queries, times)
    return result


def parse_args(argv: list[str] | None, defaults: Settings) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="direct3d_mlx",
        description="Make a detailed mesh from an RGBA cutout: a VecShape coarse mesh, refined "
        "by the Direct3D-V3 cascade. With --coarse, refine that mesh instead.",
        epilog=COMMANDS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("image", type=Path, help="RGBA image with the background removed")
    p.add_argument("-o", "--output", type=Path, required=True, help="output mesh (.glb/.obj/.ply)")
    p.add_argument(
        "--coarse", type=Path, help="coarse mesh aligned with the image (skips VecShape)"
    )
    p.add_argument("--save-coarse", type=Path, help="also write the VecShape coarse mesh here")
    p.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=defaults.resolution)
    p.add_argument(
        "--dtype", choices=sorted(DTYPES),
        help="precision of every model (default: what the Direct3D-V3 snapshot asks for, and "
        "fp16 for VecShape)",
    )  # fmt: skip
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    p.add_argument(
        "--target-faces", type=int, default=defaults.target_faces, help="0 keeps every face"
    )
    p.add_argument("--model-dir", type=Path, help="local Direct3D-V3 snapshot (else the Hub)")
    p.add_argument("--encoder-dir", type=Path, help="local DINOv3 snapshot (else the Hub)")
    _add_coarse_options(p, prefix="coarse-")
    args = p.parse_args(argv)
    _check_coarse_options(p, args.coarse_steps, args.coarse_levels)
    if args.coarse and args.save_coarse:
        p.error("--save-coarse needs VecShape to run, so it cannot be combined with --coarse")
    return args


def convert_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="direct3d_mlx convert",
        description="Write a Direct3D-V3 snapshot's configs and weights in fp16 or bf16.",
    )
    p.add_argument("src", type=Path, help="Direct3D-V3 snapshot dir")
    p.add_argument("dst", type=Path, help="output dir")
    p.add_argument(
        "--dtype", choices=("fp16", "bf16"), help="default: what the snapshot asks for, else fp16"
    )
    p.add_argument("--source", default="", help="stored in the weight metadata, e.g. repo@commit")
    args = p.parse_args(argv)
    try:
        written = convert_snapshot(
            args.src,
            args.dst,
            dtype=DTYPES[args.dtype] if args.dtype else model_dtype(args.src),
            source=args.source,
            on_stage=lambda name, n: log.info("%s: %d tensors", name, n),
        )
    except Direct3DError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    size = sum(f.stat().st_size for f in written) / 1e9
    log.info("wrote %d weight files (%.1f GB) under %s", len(written), size, args.dst)
    return 0


def coarse_main(argv: list[str], settings: Settings) -> int:
    p = argparse.ArgumentParser(
        prog="direct3d_mlx coarse",
        description="Make a coarse mesh from an RGBA cutout with VecShape. The result is the "
        "--coarse input of the main command.",
    )
    p.add_argument("image", type=Path, help="RGBA image with the background removed")
    p.add_argument("-o", "--output", type=Path, required=True, help="output mesh (.obj/.glb/.ply)")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    p.add_argument("--seed", type=int, default=settings.seed)
    p.add_argument("--target-faces", type=int, default=0, help="simplify to this; 0 keeps all")
    _add_coarse_options(p, prefix="")
    args = p.parse_args(argv)
    _check_coarse_options(p, args.steps, args.levels)
    start = time.perf_counter()
    try:
        result = _make_coarse(
            read_rgba(args.image),
            settings=settings,
            dtype=DTYPES[args.dtype],
            seed=args.seed,
            steps=args.steps,
            levels=args.levels,
            vecshape_dir=args.vecshape_dir,
            dinov2_dir=args.dinov2_dir,
        )
        v, f = simplify(result.vertices, result.faces, args.target_faces or None)
        write_mesh(args.output, v, f)
    except Direct3DError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    log.info("wrote %s (%d faces) in %.0fs", args.output, len(f), time.perf_counter() - start)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["convert"]:
        return convert_main(argv[1:])
    settings = Settings.from_env()
    if argv[:1] == ["coarse"]:
        return coarse_main(argv[1:], settings)
    args = parse_args(argv, settings)
    settings = replace(settings, resolution=args.resolution, seed=args.seed)
    stages = tuple(r for r in RESOLUTIONS if r <= settings.resolution)
    start = time.perf_counter()
    try:
        model_dir = args.model_dir or snapshot(settings.model_repo, denoiser_files(stages))
        dtype = DTYPES[args.dtype] if args.dtype else model_dtype(model_dir)
        log.info("refine: %s", str(dtype).removeprefix("mlx.core."))
        encoder_dir = args.encoder_dir or snapshot(settings.image_encoder_repo, ENCODER_FILES)
        rgba = read_rgba(args.image)
        if args.coarse:
            vertices, faces = read_mesh(args.coarse)
        else:
            coarse = _make_coarse(
                rgba,
                settings=settings,
                dtype=DTYPES[args.dtype or "fp16"],
                seed=settings.seed,
                steps=args.coarse_steps,
                levels=args.coarse_levels,
                vecshape_dir=args.vecshape_dir,
                dinov2_dir=args.dinov2_dir,
            )
            vertices, faces = coarse.vertices, coarse.faces
            if args.save_coarse:
                write_mesh(args.save_coarse, vertices, faces)
        encoder = load_image_encoder(encoder_dir, dtype=dtype)
        result = generate(
            rgba,
            vertices,
            faces,
            model_dir=model_dir,
            encoder=encoder,
            stages=stages,
            max_tokens=args.max_tokens,
            seed=settings.seed,
            dtype=dtype,
            on_step=lambda stage, i, n: log.info("stage %d: step %d/%d", stage, i, n),
        )
        v, f = simplify(result.vertices, result.faces, args.target_faces or None)
        write_mesh(args.output, v, f)
    except Direct3DError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for stage in result.stages:
        times = ", ".join(f"{k} {s:.1f}s" for k, s in stage.seconds.items())
        log.info("stage %d: %d tokens, %d faces; %s", stage.resolution, stage.tokens,
                 len(stage.faces), times)  # fmt: skip
    log.info("wrote %s (%d faces) in %.0fs", args.output, len(f), time.perf_counter() - start)
    return 0
