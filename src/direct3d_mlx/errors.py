"""Exception hierarchy for direct3d_mlx."""

from __future__ import annotations


class Direct3DError(Exception):
    """Base for every error this package raises."""


class EmptyVolumeError(Direct3DError):
    """The coarse mesh produced no occupied patches, or the SDF has no surface crossing."""


class TokenBudgetError(Direct3DError):
    """The coarse mesh needs more sparse tokens than max_tokens allows at this resolution."""


class WeightMismatchError(Direct3DError):
    """A checkpoint's tensor names or shapes do not match the configured model."""


class NonFiniteError(Direct3DError):
    """A model returned NaN or infinity, usually because it does not fit in fp16."""


class InputImageError(Direct3DError):
    """The conditioning image is not a usable RGBA cutout."""


class ModelDownloadError(Direct3DError):
    """A model snapshot could not be fetched (missing repo, gated access, network)."""
