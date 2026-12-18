# Newton-Schulz integration in Muon

## Recurrence

```text
X = G / max(||G||, eps), oriented so rows <= columns
A = X @ X.T
B = b * A + c * (A @ A)
X = a * X + B @ X
```

## Architecture

The Python module [`astrai/extension/newton_schulz.py`](../../../astrai/extension/newton_schulz.py)
exposes a thin public API (`newton_schulz`, `syrk_out`, `normalize`) over three
compiled `torch.ops.astrai` operators registered in
[`csrc/newton_schulz/bindings.cpp`](../../../csrc/newton_schulz/bindings.cpp):

- `newton_schulz(x, steps, a, b, c, eps) -> Tensor`
- `ns_syrk_out(x, output, addend, alpha, beta, tile="")`
- `ns_normalize(x, eps) -> Tensor`

All execution strategy routing lives in a single `Strategy` selector inside
[`csrc/newton_schulz/entry.cpp`](../../../csrc/newton_schulz/entry.cpp):

- **`Strategy::FusedSmallM`** (`M <= 512`, row-major, 64-aligned, concurrent CTA budget satisfied):
  launches [`ns_fused_small_m_kernel<64, 64, SrcT>`](../../../csrc/include/kernel/newton_schulz/fused_small_m.cuh)
  once to run Pass 0 Frobenius normalization and all recurrence iterations with
  aliased 32 KB shared memory (`REG:80, STACK:0`), lock-free per-batch barriers,
  tile-atomic Split-K on Stage 1, and direct coalesced Stage 2/3 (**zero cuBLAS**).
- **`Strategy::SyrkHybrid`** (`M > 512` or column-major / tall inputs):
  1. Deterministic vectorized Frobenius normalization via
     [`ns_sumsq_kernel` / `ns_scale_kernel`](../../../csrc/include/kernel/newton_schulz/normalize.cuh).
  2. Pure RankK triangular SYRK (`syrk_kernel` in `csrc/newton_schulz/kernels.cu`)
     with `__nv_bfloat162` addend loads and coalesced `uint4` symmetric mirror
     stores for Stage 1 (`X @ X.T`) and Stage 2 (`b * A + c * A^2`), with
     occupancy-weighted C++-cached tile selection (`select_syrk_tile`).
  3. Dense cuBLAS (`at::addmm_out` / `at::baddbmm_out`) for Stage 3 (`a * X + B @ X`),
     preserving column-major views on tall inputs to avoid layout-transition copies.
- **`Strategy::TorchFallback`**:
  ATen BF16 recurrence for CPU, non-multiple-of-64, unaligned, non-dense, or
  deterministic-mode calls.

```python
from astrai.extension import newton_schulz

result = newton_schulz(matrix, (3.4445, -4.775, 2.0315), steps=5, backend="auto")
```

## Muon & Batched Updates

`backend="torch"` remains the function default. Enable native CUDA NS in Muon
with `MuonAdamW(..., use_ns_kernels=True)` or `muon_ns_kernels=True`.

- A BF16 input is normalized in place (matching PyTorch's `_zeropower_via_newtonschulz`);
  FP32 inputs are never mutated (normalized into a BF16 buffer).
- `ShardedMuon` passes a copy for BF16 non-Nesterov momentum so raw EMA state
  survives, and groups plain parameters by shape up to `ns_batch_size` into
  `[batch, rows, columns]` batches where each matrix is normalized and
  orthogonalized independently.

## Verification & Benchmarks

```bash
pytest -q tests/kernels/test_muon_ns.py tests/extension/test_extension_contracts.py tests/extension/test_backend.py
python csrc/benchmark/benchmark_muon_ns.py --rows 1536 --cols 6912 --mode eager
python csrc/benchmark/benchmark_muon_ns.py --model <model-directory> --scope step --dtype bf16
```
