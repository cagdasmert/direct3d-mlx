"""x0-prediction sampler. Port of upstream's `sample_x0`
(`direct3d/schedulers/x0_prediction_sampler.py`).

Depends on: numpy, mlx; `SamplingConfig` from types, `NonFiniteError` from errors. The denoiser and
the noise come in as arguments: `noise` yields the initial latents and then one draw per step, so a
parity run can replay the reference's torch noise exactly. Upstream evaluates the unconditional
branch on every step and mixes it in with weight 1 outside `cfg_interval`; this skips it there
instead (the same value up to rounding, and three fewer denoiser calls at 15 steps).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import mlx.core as mx
import numpy as np

from direct3d_mlx.errors import NonFiniteError
from direct3d_mlx.types import SamplingConfig

Denoiser = Callable[[mx.array, mx.array, mx.array], mx.array]
"""`(latents [T, C], t [1], context [1, S, D]) -> x0 prediction [T, C]`."""


def timesteps(steps: int) -> np.ndarray:
    """`steps + 1` float32 times from 0 to 1, computed as `torch.linspace` does."""
    count = steps + 1
    step = np.float64(np.float32(1.0) / np.float32(steps))  # float32 step, fused multiply-add
    i = np.arange(count, dtype=np.float64)
    head = i * step
    tail = 1.0 - (count - 1 - i) * step
    return np.where(i < count // 2, head, tail).astype(np.float32)


def guidance_at(t: float, sampling: SamplingConfig) -> float:
    low, high = sampling.cfg_interval
    inside = t < high and (low == 0 or t > low)
    return sampling.guidance_scale if inside else 1.0


def mlx_noise(shape: tuple[int, ...], *, seed: int) -> Iterator[mx.array]:
    """Endless standard-normal draws from MLX's generator (not the torch stream)."""
    key = mx.random.key(seed)
    while True:
        key, sub = mx.random.split(key)
        yield mx.random.normal(shape, key=sub)


def sample_x0(
    denoise: Denoiser,
    context: mx.array,
    noise: Iterator[mx.array],
    *,
    sampling: SamplingConfig,
    on_step: Callable[[int, int], None] | None = None,
) -> mx.array:
    """Run the sampler; returns the final SDF latents `[T, C]` (float32).

    Raises `NonFiniteError` at the first step whose prediction holds a NaN or an infinity:
    clamping would hide the infinity, and a NaN spreads to every token on the next step.
    """
    lo, hi = sampling.clamp_range
    if lo > hi:
        raise ValueError("clamp_range needs lower <= upper")
    latents = next(noise).astype(mx.float32)
    uncond = mx.zeros_like(context) if sampling.guidance_scale > 1 else None
    times = timesteps(sampling.steps)
    for i in range(sampling.steps):
        t, t_next = float(times[i]), float(times[i + 1])
        t_arr = mx.array(times[i : i + 1])
        output = denoise(latents, t_arr, context).astype(mx.float32)
        scale = guidance_at(t, sampling)
        if uncond is not None and scale != 1.0:
            x_uncond = denoise(latents, t_arr, uncond).astype(mx.float32)
            output = x_uncond + scale * (output - x_uncond)
        finite = mx.all(mx.isfinite(output))
        output = mx.clip(output, lo, hi)
        keep = float(np.float32(1.0) - times[i + 1])  # float32 arithmetic, as upstream
        latents = output * t_next + keep * next(noise).astype(mx.float32)
        mx.eval(latents, finite)
        if not finite.item():
            raise NonFiniteError(f"NaN or infinity at step {i + 1} of {sampling.steps}")
        if on_step is not None:
            on_step(i + 1, sampling.steps)
    return latents
