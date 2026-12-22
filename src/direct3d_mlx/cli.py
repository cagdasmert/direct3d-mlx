"""`python -m direct3d_mlx image.png --coarse coarse.obj -o mesh.glb` (refine),
`... coarse image.png -o coarse.obj` (VecShape coarse mesh) or `... convert SRC DST`."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import mlx.core as mx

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
)

DTYPES = {"fp16": mx.float16, "bf16": mx.bfloat16, "fp32": mx.float32}
log = logging.getLogger("direct3d_mlx")


def parse_args(argv: list[str] | None, defaults: Settings) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="direct3d_mlx",
        description="Refine a coarse mesh into a detailed one from an RGBA cutout (Direct3D-V3).",
    )
    p.add_argument("image", type=Path, help="RGBA image with the background removed")
    p.add_argument("--coarse", type=Path, required=True, help="coarse mesh aligned with the image")
    p.add_argument("-o", "--output", type=Path, required=True, help="output mesh (.glb/.obj/.ply)")
    p.add_argument("--resolution", type=int, choices=RESOLUTIONS, default=defaults.resolution)
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--max-tokens", type=int, default=defaults.max_tokens)
    p.add_argument(
        "--target-faces", type=int, default=defaults.target_faces, help="0 keeps every face"
    )
    p.add_argument("--model-dir", type=Path, help="local Direct3D-V3 snapshot (else the Hub)")
    p.add_argument("--encoder-dir", type=Path, help="local DINOv3 snapshot (else the Hub)")
    return p.parse_args(argv)


def convert_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="direct3d_mlx convert",
        description="Write a Direct3D-V3 snapshot's configs and weights in fp16 or bf16.",
    )
    p.add_argument("src", type=Path, help="Direct3D-V3 snapshot dir")
    p.add_argument("dst", type=Path, help="output dir (upload this to the Hub)")
    p.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    p.add_argument("--source", default="", help="stored in the weight metadata, e.g. repo@commit")
    args = p.parse_args(argv)
    try:
        written = convert_snapshot(
            args.src,
            args.dst,
            dtype=DTYPES[args.dtype],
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
        "--coarse input of the refine command.",
    )
    p.add_argument("image", type=Path, help="RGBA image with the background removed")
    p.add_argument("-o", "--output", type=Path, required=True, help="output mesh (.obj/.glb/.ply)")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    p.add_argument("--seed", type=int, default=settings.seed)
    p.add_argument(
        "--steps", type=int,
        help="sampling steps (default: the model's, 50); far fewer can give a broken mesh",
    )  # fmt: skip
    p.add_argument(
        "--levels", type=int, default=3,
        help="refinements of the 65^3 field lattice; 3 gives 513^3, 2 is faster and coarser",
    )  # fmt: skip
    p.add_argument("--target-faces", type=int, default=0, help="simplify to this; 0 keeps all")
    p.add_argument("--model-dir", type=Path, help="local VecShape snapshot (else the Hub)")
    p.add_argument("--encoder-dir", type=Path, help="local DINOv2-L snapshot (else the Hub)")
    args = p.parse_args(argv)
    if args.steps is not None and args.steps < 1 or args.levels < 0:
        p.error("--steps must be >= 1 and --levels >= 0")
    try:
        model_dir = args.model_dir or snapshot(settings.vecshape_repo, VECSHAPE_FILES)
        encoder_dir = args.encoder_dir or snapshot(settings.coarse_encoder_repo, ENCODER_FILES)
        rgba = read_rgba(args.image)
        dtype = DTYPES[args.dtype]
        start = time.perf_counter()
        models = load_vecshape(model_dir, dtype=dtype)
        encoder = load_dinov2(encoder_dir, dtype=dtype)
        result = coarse_mesh(
            rgba,
            models=models,
            encoder=encoder,
            seed=args.seed,
            steps=args.steps,
            levels=args.levels,
            on_step=lambda i, n: log.info("step %d/%d", i, n),
        )
        v, f = simplify(result.vertices, result.faces, args.target_faces or None)
        write_mesh(args.output, v, f)
    except Direct3DError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    times = ", ".join(f"{k} {s:.1f}s" for k, s in result.seconds.items())
    log.info("%d field queries; %s", result.queries, times)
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
    try:
        model_dir = args.model_dir or snapshot(settings.model_repo, denoiser_files(stages))
        encoder_dir = args.encoder_dir or snapshot(settings.image_encoder_repo, ENCODER_FILES)
        rgba = read_rgba(args.image)
        vertices, faces = read_mesh(args.coarse)
        dtype = DTYPES[args.dtype]
        start = time.perf_counter()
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
