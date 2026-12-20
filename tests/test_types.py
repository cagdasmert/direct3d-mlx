from __future__ import annotations

from direct3d_mlx.types import StageConfig

# Verbatim from wushuang98/Direct3D-V3 shape_transformers_512/config.json (2026-12-09).
STAGE_512 = {
    "resolution": 512,
    "mc_threshold": 0.1,
    "image_size": 512,
    "denoiser": {
        "in_channels": 1,
        "hidden_size": 1536,
        "context_dim": 5120,
        "depth": 17,
        "num_heads": 16,
        "patch_size": 8,
        "decoder_hidden_size": 8,
        "num_decoder_blocks": 2,
        "qk_norm": True,
        "qkv_bias": False,
        "window_size": 32,
        "shift_window": 16,
        "time_factor": 1000,
    },
    "sampling": {
        "clamp_range": [-1.0, 1.0],
        "steps": 15,
        "guidance_scale": 4.0,
        "cfg_interval": [0.1, 0.9],
    },
}


def test_stage_config_parses_upstream_json() -> None:
    cfg = StageConfig.from_dict(STAGE_512)
    assert cfg.denoiser.head_dim == 96
    assert cfg.sampling.cfg_interval == (0.1, 0.9)
    assert cfg.resolution // cfg.denoiser.patch_size == 2 * cfg.denoiser.window_size
