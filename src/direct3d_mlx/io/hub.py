"""Resolve model snapshots on the Hugging Face Hub. Depends on: huggingface_hub."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

from direct3d_mlx.errors import ModelDownloadError

ENCODER_FILES = ("config.json", "model.safetensors")
VECSHAPE_FILES = ("model_index.json", "dit/*", "vae_decoder/*")


def denoiser_files(resolutions: tuple[int, ...]) -> tuple[str, ...]:
    """Patterns for the shared configs plus only the stages a run uses."""
    return ("config.json", "model_index.json", *(f"shape_transformers_{r}/*" for r in resolutions))


def snapshot(repo: str, patterns: tuple[str, ...]) -> Path:
    """Local snapshot dir of `repo` with the files matching `patterns`, downloading if needed."""
    try:
        return Path(snapshot_download(repo, allow_patterns=list(patterns)))
    except GatedRepoError as error:
        raise ModelDownloadError(
            f"{repo} is gated: accept its licence at https://huggingface.co/{repo} and log in "
            "with `hf auth login`"
        ) from error
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        raise ModelDownloadError(f"{repo}: {error}") from error
