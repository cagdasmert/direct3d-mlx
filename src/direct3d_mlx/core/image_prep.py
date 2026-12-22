"""Turn an RGBA cutout into encoder input pixels. Ports Direct3D-V3's `prepare_image`
(`direct3d/utils/image.py`) with the resize/normalise in `DINOv3FeatureExtractor.forward`, and
VecShape's `prepare_image` (`vecshape/utils/image.py`) with `DINOv2FeatureExtractor.forward`.

Depends on: numpy, pillow (for the bilinear resize only, so it matches torchvision on PIL
images bit for bit). Upstream feeds the encoder BGR pixels (it flips channels after
compositing), and normalises them with the RGB ImageNet statistics; this keeps both.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

PREP_SIZE = 1536
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def composite_square(rgba: np.ndarray, *, background: int = 127, bgr: bool = True) -> np.ndarray:
    """Crop to the alpha bounding box, composite over `background`, pad white to square.

    `rgba` is uint8 `[H, W, 4]`; returns uint8 `[S, S, 3]`, flipped to BGR if `bgr`. The crop is
    skipped when under 0.1% of pixels are foreground, as upstream does. Direct3D-V3 uses the
    defaults; VecShape uses `background=255, bgr=False`.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"expected an RGBA array [H, W, 4], got {rgba.shape}")
    foreground = rgba[:, :, 3] > 0
    if foreground.mean() >= 0.001:
        rows, cols = np.where(foreground)
        rgba = rgba[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    alpha = rgba[:, :, 3:] / 255.0
    rgb = (background * (1 - alpha) + rgba[:, :, :3] * alpha).astype(np.uint8)
    pixels = rgb[:, :, ::-1] if bgr else rgb
    height, width = pixels.shape[:2]
    side = max(height, width)
    top, left = (side - height) // 2, (side - width) // 2
    out = np.full((side, side, 3), 255, dtype=np.uint8)
    out[top : top + height, left : left + width] = pixels
    return out


def resize_bilinear(image: np.ndarray, size: int = PREP_SIZE) -> np.ndarray:
    """uint8 `[S, S, 3]` → float32 `[size, size, 3]` in [0, 1] (PIL bilinear, like torchvision)."""
    source = Image.fromarray(np.ascontiguousarray(image))
    resized = source.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _cubic(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    x = np.abs(x)
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


def _triangle(x: np.ndarray) -> np.ndarray:
    return np.maximum(1.0 - np.abs(x), 0.0)


def _aa_weights(in_size: int, out_size: int, *, bilinear: bool = False) -> np.ndarray:
    """Dense `[out, in]` antialiased weights (torch `antialias=True`, PIL's filters):
    bicubic (a = -0.5, support 2) by default, triangle (support 1) if `bilinear`."""
    kernel, radius = (_triangle, 1.0) if bilinear else (_cubic, 2.0)
    scale = in_size / out_size
    support = radius * scale if scale >= 1 else radius
    inv = 1.0 / scale if scale >= 1 else 1.0
    weights = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), in_size)
        w = kernel((np.arange(lo, hi) - center + 0.5) * inv)
        weights[i, lo:hi] = w / w.sum()
    return weights


def resize_bicubic_aa(image: np.ndarray, size: int, *, bilinear: bool = False) -> np.ndarray:
    """float `[H, W, C]` → `[size, size, C]`, matching `F.interpolate(bicubic, antialias=True)`
    (or `bilinear` with antialiasing, torchvision's tensor `resize` default, if `bilinear`)."""
    h, w = image.shape[:2]
    if (h, w) == (size, size):
        return image.astype(np.float32)
    rows = _aa_weights(h, size, bilinear=bilinear).astype(np.float32)
    cols = _aa_weights(w, size, bilinear=bilinear).astype(np.float32)
    c = image.shape[2]
    out = (rows @ image.astype(np.float32).reshape(h, w * c)).reshape(size, w, c)
    out = (cols @ out.transpose(1, 0, 2).reshape(w, size * c)).reshape(size, size, c)
    result: np.ndarray = out.transpose(1, 0, 2)
    return np.ascontiguousarray(result)


def normalize(image: np.ndarray) -> np.ndarray:
    """Subtract the ImageNet mean and divide by its std, per channel."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    result: np.ndarray = (image - mean) / std
    return result


def encoder_pixels(rgba: np.ndarray, image_size: int) -> np.ndarray:
    """RGBA cutout → normalised float32 `[image_size, image_size, 3]` encoder input."""
    prepared = resize_bilinear(composite_square(rgba))
    return normalize(resize_bicubic_aa(prepared, image_size)).astype(np.float32)


def vecshape_pixels(rgba: np.ndarray, *, canvas: int = 1024, image_size: int = 518) -> np.ndarray:
    """RGBA cutout → VecShape's normalised float32 `[image_size, image_size, 3]` DINOv2 input:
    white composite, RGB, PIL bilinear to `canvas`, then antialiased bilinear to `image_size`."""
    prepared = resize_bilinear(composite_square(rgba, background=255, bgr=False), canvas)
    return normalize(resize_bicubic_aa(prepared, image_size, bilinear=True)).astype(np.float32)
