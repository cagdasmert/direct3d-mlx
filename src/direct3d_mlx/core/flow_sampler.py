"""VecShape's Euler sampler for its velocity-prediction DiT. Port of
`vecshape/schedulers/velocity_prediction_sampler.py` (MIT) at commit d92b1cb.

Depends on: mlx, numpy. Sigmas run from 0 (noise) to 1 (data). The CFG batch puts the
image-conditioned row first, and CFG is on whenever `guidance_scale > 0`, as upstream. Upstream's
last step always has `dt = 0` and leaves the latents unchanged, so its forward pass is skipped.
The rounding matches upstream: the timestep takes the latents' dtype (float32 on the first step,
the model's dtype after), and `dt * velocity` is rounded to the velocity's dtype.
"""

from __future__ import annotations

from collections.abc import Callable

import mlx.core as mx
import numpy as np

Velocity = Callable[[mx.array, mx.array, mx.array], mx.array]
"""`(latents [B, N, D], times [B] in [0, 1], context [B, M, C]) -> velocity [B, N, D]`."""


def flow_schedule(steps: int, training_timesteps: int) -> tuple[np.ndarray, np.ndarray]:
    """float32 `(timesteps, dt)` per step: `linspace(0, 1, steps) * T` and the sigma deltas."""
    sigmas = np.linspace(0, 1, steps).astype(np.float32)
    timesteps = sigmas * np.float32(training_timesteps)
    deltas = np.concatenate([sigmas[1:], np.ones(1, np.float32)]) - sigmas
    return timesteps.astype(np.float32), deltas.astype(np.float32)


def model_time(t: np.float32, training_timesteps: int, dtype: mx.Dtype) -> float:
    """`t.to(dtype) / T` as upstream computes it (division rounded in `dtype`)."""
    if dtype == mx.float16:
        return float(np.float16(t) / np.float16(training_timesteps))
    if dtype == mx.bfloat16:
        bf = mx.array(float(t), dtype=mx.bfloat16)
        return float(np.float32((bf / training_timesteps).astype(mx.float32)))
    return float(np.float32(t) / np.float32(training_timesteps))


def sample_velocity(
    model: Velocity,
    latents: mx.array,
    context: mx.array,
    *,
    steps: int,
    guidance_scale: float,
    training_timesteps: int,
    on_step: Callable[[int, int], None] | None = None,
) -> mx.array:
    """Integrate `latents` (float32 `[1, N, D]`) from noise to data.

    `context` is `[1, M, C]` image tokens; the unconditional row is zeros, as upstream builds
    it. `on_step(done, total)` reports each step.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    timesteps, deltas = flow_schedule(steps, training_timesteps)
    use_cfg = guidance_scale > 0
    if use_cfg:
        context = mx.concatenate([context, mx.zeros_like(context)], axis=0)
    for i in range(steps):
        dt = deltas[i]
        if dt == 0 and i > 0:
            # (latents.float() + 0 * v).to(v.dtype) is the latents themselves from step 1 on.
            if on_step is not None:
                on_step(i + 1, steps)
            continue
        batch = mx.concatenate([latents, latents], axis=0) if use_cfg else latents
        t = model_time(timesteps[i], training_timesteps, latents.dtype)
        velocity = model(batch, mx.full((batch.shape[0],), t, dtype=latents.dtype), context)
        if use_cfg:
            v_cond, v_uncond = velocity[:1], velocity[1:]
            velocity = v_uncond + guidance_scale * (v_cond - v_uncond)
        step = (float(dt) * velocity.astype(mx.float32)).astype(velocity.dtype)
        latents = (latents.astype(mx.float32) + step.astype(mx.float32)).astype(velocity.dtype)
        mx.eval(latents)
        if on_step is not None:
            on_step(i + 1, steps)
    return latents
