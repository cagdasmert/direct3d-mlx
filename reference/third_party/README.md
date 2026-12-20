# Third-party code (not committed)

Everything in this folder except this file is gitignored. Fetch it again with the commands below.

## VecShape — makes the coarse meshes that Direct3D-V3 refines

- Source: https://github.com/DreamTechAI/VecShape
- Pinned commit: `d92b1cb522ff1b5979ffd671cdbc343807f21bc4` ("Release VecShape inference pipeline", 2026-11-27).
  This is the commit the Direct3D-V3 Space installs.
- Weights: `wushuang98/VecShape` @ `91ce3b055dd3564e5db9f519e5a63195ce640050`, via
  `modelctl pull wushuang98/VecShape --to external --revision 91ce3b0…`.
  Conditioning uses `facebook/dinov2-large` (Apache-2.0, not gated).
- Licence: MIT, **except** the region attention in `vecshape/models/decoder.py` and the
  hierarchical grid in `vecshape/utils/mesh.py`. Those are derived from Tencent Hunyuan FlashVDM
  and stay under its community licence, which excludes the EU, UK and South Korea (see `NOTICE`
  and docs/decisions.md D2).

```bash
git clone --filter=blob:none https://github.com/DreamTechAI/VecShape reference/third_party/VecShape
git -C reference/third_party/VecShape checkout d92b1cb522ff1b5979ffd671cdbc343807f21bc4
```

On the Mac it runs through `reference/shims/` (`flash_attn_func` → SDPA). Its pipeline hardcodes CUDA
(`.to()` refuses other devices; `torch.autocast("cuda")`, `torch.cuda.empty_cache()`), so the runner
has to patch those three spots. The vendored files stay unedited.
