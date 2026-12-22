"""Turn a Direct3D-V3 snapshot into the MLX release layout: same files, weights stored as fp16.

Depends on: mlx; `WeightMismatchError` from errors. The output keeps the upstream layout
(`model_index.json`, `config.json`, `shape_transformers_<res>/{config.json,model.safetensors}`)
and tensor names, so `pipeline.load_denoiser` reads either repo unchanged. Loading the fp16 files
in fp16 gives bit-identical weights to casting the fp32 originals at load time.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx

from direct3d_mlx.errors import WeightMismatchError

COPIED = ("model_index.json", "config.json", "LICENSE")


def stage_dirs(snapshot: Path) -> list[Path]:
    """`shape_transformers_<res>` dirs of a snapshot, lowest resolution first."""
    found = [p for p in snapshot.glob("shape_transformers_*") if p.is_dir()]
    if not found:
        raise WeightMismatchError(f"{snapshot}: no shape_transformers_* dirs")
    return sorted(found, key=lambda p: int(p.name.rsplit("_", 1)[1]))


def convert_snapshot(
    src: Path,
    dst: Path,
    *,
    dtype: mx.Dtype = mx.float16,
    source: str = "",
    on_stage: Callable[[str, int], None] | None = None,
) -> list[Path]:
    """Write `src`'s configs and `dtype` weights under `dst`; return the weight files written.

    `source` is stored in each file's metadata (e.g. `wushuang98/Direct3D-V3@<commit>`).
    Raises `WeightMismatchError` if a tensor stops being finite after the cast.
    """
    dst.mkdir(parents=True, exist_ok=True)
    for name in COPIED:
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
    written = []
    for stage in stage_dirs(src):
        out = dst / stage.name
        out.mkdir(exist_ok=True)
        shutil.copyfile(stage / "config.json", out / "config.json")
        tensors = mx.load(str(stage / "model.safetensors"))
        if not isinstance(tensors, dict):
            raise WeightMismatchError(f"{stage}: model.safetensors is not a safetensors archive")
        cast = {k: v.astype(dtype) for k, v in tensors.items()}
        bad = sorted(k for k, v in cast.items() if not mx.all(mx.isfinite(v)).item())
        if bad:
            raise WeightMismatchError(f"{stage.name}: not finite as {dtype}: {', '.join(bad[:5])}")
        metadata = {"format": "mlx", "source": source} if source else {"format": "mlx"}
        mx.save_safetensors(str(out / "model.safetensors"), cast, metadata=metadata)
        written.append(out / "model.safetensors")
        if on_stage is not None:
            on_stage(stage.name, len(cast))
        del tensors, cast
        mx.clear_cache()
    return written
