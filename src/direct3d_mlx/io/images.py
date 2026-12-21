"""Decode the conditioning image. Depends on: numpy, pillow; errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from direct3d_mlx.errors import InputImageError


def read_rgba(path: Path) -> np.ndarray:
    """uint8 `[H, W, 4]`. The image must already be a cutout: RGBA, background removed."""
    with Image.open(path) as image:
        if image.mode != "RGBA":
            raise InputImageError(f"{path} is {image.mode}, not RGBA; cut the background out first")
        return np.asarray(image).copy()
