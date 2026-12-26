# vllm_flash_attn 2.7.2.post1 — gb10 cu134 (2.7.2.post1+gb10.cu134.202612260724)

Single-arch vllm_flash_attn wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (FA2_TUNED_ARCH=12.1a, no PTX, FA2 only), CUDA 13.4.

- Release label: 202612260724 (UTC build time, YYYYMMDDhhmm)
- Built from commit 237808abceb0dbeac218b639b04b4c6c29b0d93a; tested at 237808abceb0dbeac218b639b04b4c6c29b0d93a
- Built and tested against torch 2.15.0+gb10.cu134.202612260544 (https://github.com/zbrad/pytorch/releases/tag/v2.15.0%2Bgb10.cu134.202612260544)
- Upstream base: cb32b88131573a3d10784b851e583f3d8d47d406, the commit vLLM v0.36.0 (and v0.36.0rc2) pins in
  `cmake/external_projects/vllm_flash_attn.cmake`; merged in 237808abce (was b273a02621)
- Wheel sha256: 9b7635df9306b499567a7fa65cec058d9df2bff2adf04be7683a550ad56cfc10

## Changes since 2.7.2.post1+gb10.cu134.202612260711

- **Upstream moved to the commit vLLM v0.36.0 pins** (cb32b88131, 9 upstream commits past b273a02621). This repo
  follows the commit a vLLM release pins, as upstream publishes no usable release tags. Most of the nine are Hopper
  CuTe-DSL work (SM90 FP8 and head_dim 512 forward), which this FA2-only build does not compile. Two change this wheel:
  - vllm-project/flash-attention#222 disables FA2's append-KV kernels: the 720 split-KV instantiations with
    `Append_KV=true` are gone (2904 kernels -> 2040; no kernel added). `flash_attn_with_kvcache` with new k/v to
    append is therefore not available in this build. vLLM pins this same commit, and its wrapper
    (`vllm/vllm_flash_attn/flash_attn_interface.py` at v0.36.0) defines `flash_attn_varlen_func` but no
    `flash_attn_with_kvcache`; the only caller of that name is the ROCm AITER backend.
  - #216 compresses fatbins (`--compress-mode=size`, CUDA >= 13): `_vllm_fa2_C.abi3.so` is 90 MB (was 394 MB), the
    wheel 38 MB (was 89 MB).
- Same torch as 202612260711: 2.15.0+gb10.cu134.202612260544.

## Tests

Scope (from the attached test log): gates; _vllm_fa2_C load, arch and PTX checks; tuned/numeric_check.py (flash_attn_varlen_func fa_version=2 vs SDPA: plain, causal, GQA)
Skips by design: upstream's pytest suite (tests/) is not run; FA3 and FA4 are not built for this variant; no multi-GPU tests
Result: === Full test suite summary: gates + numeric check passed ===

numeric_check.py max_abs_diff is unchanged from 202612260711: plain 0.00049, causal 0.00195, GQA 0.00098.

Smoke test of the packaged wheel passed (2026-12-26T07:29:19Z): build-info stamp, library identity, numeric check
against the package, clean-venv install with the pinned torch.

The model-level check is vllm's acceptance test, run in that repo against this wheel.

## Install

```
pip install --no-deps "vllm_flash_attn @ https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.202612260724/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.202612260724-cp314-cp314-linux_aarch64.whl"
```
