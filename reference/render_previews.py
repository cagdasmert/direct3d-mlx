"""Render the README preview: input cutout | coarse mesh | refined mesh, side by side.

A small numpy renderer: every face's centroid, corners and edge midpoints are splatted into a
supersampled z-buffer and shaded by the face normal. The meshes have millions of small faces, so
this reads as a solid surface.

    uv run python reference/render_previews.py --image cut.png --coarse c.obj --refined r.npz \
        --out assets/previews/pipeline.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from direct3d_mlx.io.images import read_rgba
from direct3d_mlx.io.meshio import read_mesh


def render(v: np.ndarray, f: np.ndarray, *, size: int, yaw: float, ss: int = 2) -> Image.Image:
    """Grey shaded view of a mesh, centred and scaled to fit; y up, camera on +z."""
    a = np.radians(yaw)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    v = (v.astype(np.float64) - (v.min(0) + v.max(0)) / 2) @ rot.T
    v /= np.abs(v[:, :2]).max() * 1.08
    tri = v[f]
    c = tri.mean(1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.4, 0.5, 1.0]) / np.linalg.norm([-0.4, 0.5, 1.0])
    shade = 0.18 + 0.82 * np.clip(n @ light, 0, 1)
    side = size * ss
    # centroid, corners and edge midpoints of every face, so large faces leave no gaps
    pts = np.concatenate(
        [c, *tri.transpose(1, 0, 2), *((tri + np.roll(tri, 1, 1)) / 2).transpose(1, 0, 2)]
    )
    shade = np.tile(shade, 7)
    x = ((pts[:, 0] + 1) / 2 * (side - 1)).round().astype(int)
    y = ((1 - pts[:, 1]) / 2 * (side - 1)).round().astype(int)
    order = np.argsort(pts[:, 2])  # far first: nearer points overwrite
    img = np.full((side, side), 255.0)
    img[y[order], x[order]] = 255 * shade[order]
    out = Image.fromarray(img.astype(np.uint8))
    return out.resize((size, size), Image.Resampling.LANCZOS)


def cutout(path: Path, size: int) -> Image.Image:
    rgba = read_rgba(path)
    ys, xs = np.nonzero(rgba[..., 3])
    crop = Image.fromarray(rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], "RGBA")
    crop.thumbnail((int(size * 0.92), int(size * 0.92)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2), crop)
    return canvas


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--coarse", type=Path, required=True, help="mesh file")
    p.add_argument("--refined", type=Path, required=True, help="parity_run .npz (last stage)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=480)
    p.add_argument("--yaw", type=float, default=-25.0)
    args = p.parse_args()
    cv, cf = read_mesh(args.coarse)
    z = np.load(args.refined)
    stage = max(int(k.split("/")[0].removeprefix("stage")) for k in z.files if "/" in k)
    rv, rf = z[f"stage{stage}/vertices"], z[f"stage{stage}/faces"]
    s = args.size
    panels = [
        ("input cutout", cutout(args.image, s)),
        (f"VecShape coarse ({len(cf) / 1e6:.1f}M faces)", render(cv, cf, size=s, yaw=args.yaw)),
        (f"refined at {stage} ({len(rf) / 1e6:.1f}M faces)", render(rv, rf, size=s, yaw=args.yaw)),
    ]
    sheet = Image.new("RGB", (3 * s, s + 34), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(panels):
        sheet.paste(im.convert("RGB"), (i * s, 34))
        draw.text((i * s + 12, 10), label, fill=(60, 60, 60))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, optimize=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
