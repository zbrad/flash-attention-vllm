# vllm_flash_attn 2.7.2.post1 — gb10 cu134 (2.7.2.post1+gb10.cu134.202612260711)

Single-arch vllm_flash_attn wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FA2_TUNED_ARCH=12.1a, no PTX, FA2 only), CUDA 13.4.

- Release label: 202612260711 (UTC date of the tuned commit)
- Built from commit eca9ffabf42c17c9f88f8f83c3cb9171cd5c0c3a; tested at eca9ffabf42c17c9f88f8f83c3cb9171cd5c0c3a
- Built and tested against torch 2.15.0+gb10.cu134.202612260544 (https://github.com/zbrad/pytorch/releases/tag/v2.15.0%2Bgb10.cu134.202612260544)
- Upstream base: upstream/main merge-base b273a02621d3c94bc747df67204f591b67f38fae (unchanged from 20261113.0)
- Wheel sha256: d3d32c4ead34d7f2476753a315431603765a621325e8574f0d37d498ed376a66

## Changes since 2.7.2.post1+gb10.cu134.20261113.0

- Rebuilt against torch 2.15.0+gb10.cu134.202612260544 (was 20261112.0): same upstream v2.15.0 source, now linking
  zbrad/nccl 2.32.3; see that torch release's notes. The compiled extension links torch's C++ API, so it was rebuilt.
- No source change to the extension. The other commits since 20261113.0: tuned-common syncs (now a0da67e), the UTC
  build-stamp release label, upstream's agent rule and automation files moved to rules_advisory/ and advisory_github/,
  and package.sh reading the build stamp's tuned-common commit from tuned/vendor.json.

## Tests

Scope (from the attached test log): gates; _vllm_fa2_C load, arch and PTX checks; tuned/numeric_check.py (flash_attn_varlen_func fa_version=2 vs SDPA: plain, causal, GQA)
Skips by design: upstream's pytest suite (tests/) is not run; FA3 and FA4 are not built for this variant; no multi-GPU tests
Result: === Full test suite summary: gates + numeric check passed ===

Smoke test of the packaged wheel passed (2026-12-26T07:12:29Z): build-info stamp, library identity, numeric check against the package, clean-venv install with the pinned torch.

The model-level check is vllm's acceptance test, run in that repo against this wheel.

## Install

```
pip install --no-deps "vllm_flash_attn @ https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.202612260711/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.202612260711-cp314-cp314-linux_aarch64.whl"
```
