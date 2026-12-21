"""Resolve model snapshots on the Hugging Face Hub. Depends on: huggingface_hub."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download

DENOISER_FILES = ("config.json", "model_index.json", "shape_transformers_*/*")
ENCODER_FILES = ("config.json", "model.safetensors")


def snapshot(repo: str, patterns: tuple[str, ...]) -> Path:
    """Local snapshot dir of `repo` with the files matching `patterns`, downloading if needed."""
    return Path(snapshot_download(repo, allow_patterns=list(patterns)))
