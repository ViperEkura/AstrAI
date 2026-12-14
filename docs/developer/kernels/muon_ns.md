# Newton-Schulz integration in Muon

## Recurrence

```text
X = G / max(||G||, eps), oriented so rows <= columns
A = X @ X.T
B = b * A + c * (A @ A)
X = a * X + B @ X
```

The reusable `backend.newton_schulz.newton_schulz` function owns this recurrence,
its scratch buffers and layout selection. It accepts coefficients,
iteration count and epsilon from the caller. Muon owns momentum, Nesterov,
weight decay, learning-rate adjustment and parameter routing, then calls NS.
The native `csrc/newton_schulz/` family contains the SYRK and SYMM kernels,
a deterministic vectorized Frobenius normalization op (`ns_normalize`), a
single-launch persistent small-M recurrence kernel (`M <= 512`), and a hybrid
C++ iteration entry point (`ns_iterate`). Python still selects plans and
allocates scratch; `ns_iterate` executes the full recurrence in one extension
call:
- **Normalization (`ns_normalize`)**: deterministic two-pass `uint4`/`float4`
  Frobenius norm + scale (BF16 in-place or FP32→BF16, zero `atomicAdd`, zero
  memset needed for CUDA Graph replay).
- **Small matrices (`M <= 512`, row-major, default automatic plan)**:
  single-launch persistent `BK=64` kernel fusing Pass 0 normalization and all
  iterations with lock-free per-batch barriers, aliased 32 KB shared memory,
  tile-atomic Split-K on Stage 1, and direct coalesced Stage 2/3 (zero cuBLAS).
- **Medium/large matrices**: `plan` is the single dispatch source of truth —
  default automatic planning selects vectorized `uint4` symmetric-mirror
  triangular SYRK kernels for Stage 1 (`X @ X.T`) and Stage 2
  (`b * A + c * A^2`), and `torch` (cuBLAS `addmm`/`baddbmm`) for Stage 3
  (`a * X + B @ X`). `ns_iterate` strictly obeys the planned choices (including
  any explicit `plan.override` for SYMM). Column-major views from tall inputs
  stay column-major whenever column-major SYRK is CUDA-capable to avoid extra
  layout-transition copies.
External operator overrides retain the Python iteration fallback.

The NS backend resolves the three [symmetric operations](symmetric.md) once
before its loop, using separate dispatch decisions for the Gram matrix,
polynomial and final update. Default automatic dispatch uses the native NS
resource cost model for legal BF16 shapes, layouts and batch sizes. Optional
user-supplied plan rows override it. Unsupported inputs retain Torch operations.
Native planning uses actual kernel residency and occupancy-weighted wave input,
epilogue and local-memory traffic. It counts triangular SYRK blocks and
partial-tile output traffic; its relative work does not predict absolute
execution time. It performs no online benchmark. See the
[dispatch and planning contract](symmetric.md#native-cost-planning).

```python
from astrai.extension import newton_schulz

result = newton_schulz(matrix, (3.4445, -4.775, 2.0315), steps=5, backend="auto")
```

`backend="torch"` remains the NS function default. Enable automatic symmetric
operations for Muon with `MuonAdamW(..., use_ns_kernels=True)` or the training
option `muon_ns_kernels=True`. `policy.newton_schulz.configure(rows)` limits
automatic CUDA selection to those rows unless `heuristic=True` is supplied; a
matching Torch row always wins. A scoped `override` restores both its previous
table and heuristic setting, including after an exception. The separate
`reuse_ns_buffers` option enables only scratch reuse. Kernel selection and
scratch reuse preserve checkpoint keys. Sharded DTensor updates now pass
these same backend options to the gathered full logical matrix, then restore
the original placement. NS never runs independently on each local shard.
The supported scope is a 2D matrix on a one-dimensional mesh with `Shard(0)`,
`Shard(1)` or `Replicate`; other meshes/placements and packed 3D experts are
rejected. DTensor matrices retain the upstream grouping by logical shape, device, dtype,
mesh and placement. `batch_ns_updates` and `ns_batch_size` control bounded
sharded chunks as well as plain parameters; each matrix is normalized separately.
`ns_backend` selects dispatch independently of batching, and `reuse_ns_buffers`
also applies to gathered sharded updates.

Gather and in-place normalization both alias BF16 non-Nesterov momentum, where
the update *is* the buffer: both `newton_schulz` and PyTorch 2.13's
`_zeropower_via_newtonschulz` normalize a BF16 matrix in place, and a gather
over a one-rank mesh can return the shard itself. `ShardedMuon` hands the
orthogonalizer a copy across all paths (plain standard, buffered, and sharded),
so the state always keeps the raw EMA momentum. FP32 and Nesterov momentum
never alias. Gather, NS scratch and distribution remain full-matrix costs;
owner-only or pipelined collectives are separate work.

CUDA/NCCL tests compare parameters and exact momentum over five updates,
including zero/tiny gradients and state restore, at 2/4/8 ranks. They observe
full-matrix shape and backend arguments, not actual CUDA launches. Native
CUDA dispatch, peak memory and complete RL cost require the assigned GPU
test pool; enabling `auto` alone is not evidence of a kernel speedup.

A BF16 input is normalized in place; later
iterations use separate buffers, so the caller's normalized input survives but
its storage does not. Callers that pass a buffer they need back — the optimizer
does for BF16 non-Nesterov momentum — copy first so the raw EMA state survives. Dense transposed inputs are passed to BLAS
operations as column-major views. When automatic Gram dispatch permits row-major
scratch, the first update writes that layout directly; the final update writes
the caller's orientation directly. A measured column-work case keeps column
layout across all iterations instead. Layout changes need no standalone
transpose kernel or layout-packing copy. Inputs outside the CUDA contract retain Torch. The CUDA module exposes
SYRK, SYMM, candidate enumeration and metadata-only `kernel.newton_schulz.plan`
inspection. The optimizer does not own tile selection or plan scores.

## Batched updates

With `use_ns_kernels=True`, Muon groups plain parameters by matrix shape,
device and gradient/momentum/parameter dtypes within each optimizer group.
It packs at most `ns_batch_size` matrices at a time (default 4); the training
option is `muon_ns_batch_size`. Set it to 1 for single-matrix updates.

NS accepts `[batch, rows, columns]` and normalizes each matrix independently,
then launches the same three operations over the batch. It never concatenates
matrices into one orthogonalization problem. Only the current chunk is packed,
so temporary storage is bounded by the batch size rather than the bucket size.
A partial final chunk uses its actual size and its own dispatch key.

BF16 non-Nesterov momentum is normalized in place by the original Torch
algorithm. Packing preserves this transition by copying the normalized input
slice back to its momentum buffer; the final NS output is not copied back.
Nesterov momentum and higher-precision momentum retain their original state
semantics. Parameters without gradients are excluded. Checkpoint keys and
the sharded DTensor path remain unchanged.

The grouping follows the approach used by
[Microsoft Dion](https://github.com/microsoft/dion/blob/main/dion/muon.py)
and its [batched NS kernels](https://github.com/microsoft/dion/blob/main/dion/newton_schulz_triton.py)
([MIT license](https://github.com/microsoft/dion/blob/main/LICENSE)).
The implementation reuses AstrAI's CUDA components and existing coefficients.

## Verification and measurement

BF16 accumulation order and symmetry enforcement can change rounding.
Tests bound five-step relative L2 error to one percent on the tested matrix
shapes. Repeated optimizer updates compare parameter and exact momentum state
with Nesterov enabled and disabled. Other checks cover independent addends,
unlisted dimensions, each compiled tile, output overlap, unsupported-input
fallback, injected plans, deterministic settings and CUDA Graph replay.

```bash
python csrc/bench/benchmark_muon_ns.py --model <model-directory> --mode graph
python csrc/bench/benchmark_muon_ns.py --rows <rows> --cols <cols> --mode eager
python csrc/bench/benchmark_muon_ns.py --model <model-directory> --plan <plan.json>
python csrc/bench/benchmark_muon_ns.py --model <model-directory> --scope step --dtype bf16
python csrc/bench/benchmark_muon_ns.py --rows <rows> --cols <cols> \\
    --scope step --dtype bf16 --mode graph --profile-stages
python csrc/bench/benchmark_muon_ns.py --model <model-directory> --scope step \
    --dtype bf16 --batch-size <batch-size> --mode eager
```

Replace angle-bracket placeholders before running these commands. The benchmark
reads safetensors headers without loading weights onto the GPU. It compares
Torch Muon, scratch-buffer reuse and automatic symmetric dispatch
in interleaved order. Graph mode measures five calls per replay; eager mode
includes dispatch gaps. Header shape counts produce a weighted NS estimate.
This excludes momentum, parameter updates, AdamW and model forward/backward,
so it is not an end-to-end training speedup. Plan files may combine unique
rows from the SYRK and SYMM sweeps. Supplying a plan makes the benchmark
use table-only dispatch; without a supplied plan it evaluates the native
cost model. Inspect `kernel.newton_schulz.plan` to see model
candidates without running the benchmark, or `policy.newton_schulz.probe` to see
the automatic decision for an existing tensor.

`--profile-stages` records GPU event time for each of the five SYRK,
polynomial and SYMM operations, plus input/output layouts, selected backend,
tile, raster, and peak allocated/reserved memory. Graph mode uses external
CUDA events so each captured operation can be timed on replay. The stage
profile excludes normalization and its event instrumentation adds overhead;
compare complete optimizer steps with the ordinary interleaved timing fields.

`--scope step` includes momentum, NS, weight decay and the matrix parameter
update. `--batch-size` measures that many independent parameters in one optimizer
step for every implementation. Complete groups and the partial final group
are timed separately and multiplied by their actual counts. The result remains
a weighted estimate over shapes, excluding AdamW and model execution. `--dtype bf16|fp32` selects
input/parameter dtype; NS computation remains BF16.

## Further optimization

The five-step BF16 recurrence uses the fixed coefficients
`(3.4445, -4.775, 2.0315)`. Optimizations preserve normalization and the
BF16 materialization of the Gram matrix `A`, polynomial `B` and updated
`X` at each step. Changes to reduction order still require the one-percent
relative L2 accuracy gate. Moving `a * I` into the BF16 polynomial or
composing several updates changes these rounding boundaries.

Gram recurrence evolves square matrices and materializes the rectangular
iterate only at segment boundaries. Its exact-arithmetic equivalence does
not preserve the finite-precision semantics above. A BF16 GPU prototype with a
restart after the second iteration, compared with the existing BF16 Torch
recurrence using the same five coefficient triples, produced relative L2 errors of **1.445%** for random
`1536 x 6912` input and **17.103%** for quantized rank-1 `256 x 1536`
input. Both exceed the accuracy gate, so this approach remains excluded.

Column-major Gram plans are measured separately for each batch size. Missing
legal keys use native model fallback in hybrid mode, while table-only mode retains
Torch for missing keys. Batch size changes dispatch metadata and scheduling
waves without changing the recurrence. Candidate tile or pipeline changes
require measurement before becoming exact measured rows.

Raw epilogues, warp-level transposed stores, register prefetch and triangular
L2 grouping were evaluated without a meaningful whole-step improvement.
Producer/consumer pipelines remain a candidate for a separate generic GEMM
recipe. Candidate changes require numerical checks, CUDA Graph replay checks
and interleaved whole-recurrence or optimizer-step measurements before
entering measured dispatch.

| Primary source | License | Relevant finding |
| --- | --- | --- |
| [Quack](https://github.com/Dao-AILab/quack/blob/main/quack/gemm_sm120.py) | [Apache-2.0](https://github.com/Dao-AILab/quack/blob/main/LICENSE) | Producer/consumer pipelines and optional pingpong scheduling are candidates for generic GEMM recipes. |
| [Dao Gram Newton-Schulz](https://github.com/Dao-AILab/gram-newton-schulz/blob/main/gram_newton_schulz/gram_newton_schulz.py) | [MIT declared in metadata](https://github.com/Dao-AILab/gram-newton-schulz/blob/main/pyproject.toml); standalone license file not verified | Its FP16 iterates and default varying coefficients do not establish compatibility with this BF16 recurrence. |
| [Microsoft Dion](https://github.com/microsoft/dion/blob/main/dion/newton_schulz_triton.py) | [MIT](https://github.com/microsoft/dion/blob/main/LICENSE) | Same-shape batching and symmetric products are already implemented here. |
| [Emerging Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/main/emerging_optimizers/orthogonalized_optimizers/muon.py) | [Apache-2.0](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/main/LICENSE) | Its SYRK capability whitelist and architecture-specific tuning require compatibility checks. |
| [fused-muon](https://github.com/StarrickLiu/fused-muon/tree/main/csrc) | [Apache-2.0](https://github.com/StarrickLiu/fused-muon/blob/main/LICENSE) | Mirrored stores are already implemented; Split-K is a conditional candidate for underfilled grids. |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/blob/main/csrc/jit_kernels/impls/smxx_cublaslt.hpp) | [MIT](https://github.com/deepseek-ai/DeepGEMM/blob/main/LICENSE) | Strided-batched cuBLASLt GEMM is a fallback reference; the reviewed batched helper does not provide the required alpha/beta epilogue. |
