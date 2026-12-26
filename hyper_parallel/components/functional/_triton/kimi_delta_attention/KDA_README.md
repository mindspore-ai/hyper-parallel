# KDA Triton Backend

This directory contains the kernels retained by the `triton` KDA backend.
The `ascendc` backend has its own adapter outside this directory.

- `eager` uses Hyper-Parallel's PyTorch reference implementation and does not
  import FLA or Triton.
- `triton` uses the optional external `flash-linear-attention` package. Local
  KDA and Ulysses call FLA's public `chunk_kda` API. State-P2P uses FLA's staged
  Triton-Ascend operators around Hyper-Parallel's affine state-summary kernels.

The validated upstream revision is:

```text
fla-org/flash-linear-attention@v0.6.0
413ad2c655ece57b94bc9ddc51fdbd43cf09d984
```

The upstream project is distributed under the MIT License:
<https://github.com/fla-org/flash-linear-attention>.

Use the official release with Torch 2.10.0, torch-npu 2.10.0.post7 and
Triton-Ascend 3.6.0. After installing the compatible runtime and dependencies:

```bash
FLA_REPOSITORY="https://github.com/fla-org/flash-linear-attention"
FLA_REVISION="v0.6.0"
pip install --no-deps "git+${FLA_REPOSITORY}@${FLA_REVISION}"
```

Selecting `backend="triton"` performs a lazy runtime check for FLA >= 0.6.0,
Triton-Ascend >= 3.6.0, the NPU backend registrations, and all staged KDA APIs. Missing
or incompatible dependencies raise `RuntimeError`; there is no silent eager
fallback.

The `_triton/kimi_delta_attention/state_summary.py` file is Hyper-Parallel's
own fixed-shape affine summary implementation. FLA also exports generic CP
summaries, but their finite-precision S/G feedback differs from the Ascend local
h/dhu kernels. Its G/N path additionally constructs N, which cached-M protocols
do not need. Hyper retains the paired summaries and protocol-specific merges.
S/G follow the Ascend local h/dhu kernels; M uses explicit FP32 chunk
transfers. Backward reuses the cached local M transpose. See the
[KDA CP guide](../../../../../docs/guide/kda_context_parallel.md) for the
numerical scope and the distinction from FLA's generic CP path.
