# Attention

AstrAI exports one `attention` function from `astrai.extension`. Backend selection uses
`op_backend(attention=...)` for a strict context choice or `set_op` for a process default.

| Call | Tensor layout | Boundaries and behavior |
|---|---|---|
| `attention(q, k, v, *, mask=None, is_causal=False, scale=None)` | BSHD | Dense attention supports gradients. Boolean masks select visible keys and floating masks add to scores. |
| `attention(q, k, v, cu_seqlens_q=offsets, cu_seqlens_k=None, is_causal=False, scale=None)` | THD | Forward-only. Contiguous device int32 prefix sums delimit paired segments. Omitted KV offsets reuse Q offsets. |
| `attention(q, k, v, k_cache=kc, v_cache=vc, cache_seqlens=past, page_table=pages, cu_seqlens_q=None, mask=None, is_causal=False)` | BSHD or THD | Append the input K/V, update both caches in place, and return the attended Q rows. Packed queries require offsets; THD without offsets means one new token per request. |

All three paths support GQA. Rectangular causal attention aligns at the bottom right.
A fully masked row returns zero. The cache operator scales by `1 / sqrt(head_dim)`.
Native FP16 and BF16 kernels cover head dimensions 32, 64, 128 and 256.

## Dispatch and ownership

The public function resolves routing arguments, selects a backend with the
existing `AttentionDispatcher`, and executes it directly. There is no additional
execution wrapper or public mode parameter. Cache arguments take precedence over
rank; otherwise BSHD selects dense and THD selects varlen. Partial cache arguments,
dense offsets, and varlen masks are rejected before execution. Cache calls reject
independent KV offsets and custom scale. Gradient requirements are derived from
grad mode and Q/K/V, independently of the operation's layout. Backend capability
checks and strict/soft selection remain in this layer. CUDA, Torch and Flash
modules implement the selected calls.
The three stateless `kernel/attention.py` wrappers alone translate arguments
to the compiled ABI. They do not select backends or retain cache state.
The three native C++ entries own tensor validation before launching work:
dense checks and packing live in attention.cu, varlen in varlen.cu, and cache
in cache.cu. Shared native checks cover dtype, masks, integer bounds, scale and split settings.
Dense Q/stride extraction stays in attention.cu; cache.cu owns split workspace
allocation and its tensor lifetimes. entry.h contains only helpers used by
multiple native entries.
Python only rejects ambiguous routing options; it does not repeat native tensor
metadata checks. Torch reference entries retain the checks needed to run without
a compiled extension. Varlen prefix sums are a caller contract: start at zero, remain nondecreasing,
and end at the corresponding token total. Native varlen checks metadata without
launching a separate value-validation kernel. Torch reference execution checks
values while materializing segment indices; paged kernels retain their addressing guards.

For an unmasked single query against multiple keys, the Torch backend groups
query heads that share a KV head into independent SDPA rows. Bottom-right
causality exposes the entire live history, so this needs neither repeated K/V
heads nor a causal mask. Square calls retain their causal flag for context parallelism.
In inference, equal-length decode requests with disjoint, evenly spaced runs
of consecutive physical pages can append and attend in one batch using cache
views. On CUDA, decode batches with arbitrary physical page mappings or mixed
history lengths can also append and gather active pages into one batched SDPA
call when every request's write page is isolated, inputs do not alias cache
storage, and the temporary K/V gathers fit the memory budget. The budget
counts live slices when every request fits in one page, and whole active pages
(including tails) when requests span multiple pages.
Batches exceeding the budget or the live-token padding limit retain
request-ordered appends and reads.

GQA and MLA share the model-side scaled_dot_product_attention function, which binds the
current layer's K/V views, query offsets and workspace before calling attention.
They are adjacent in the model module; GDN and its state follow them. Extension
code does not import model cache classes.

## Query scheduling and KV addressing

Dense queries use the rectangular grid. The packed schedule finds each tile's
request from the device prefix sums. Varlen K/V uses contiguous token ranges.
Cache K/V uses physical pages, each shaped `[page_size, kv_heads, head_dim]`.
For the i-th appended token of request b:

```python
position = cache_seqlens[b] + i
block, offset = divmod(position, page_size)
physical_page = page_table[b, block]
```

The runner binds the batch's page table and past lengths once per step.
The workspace derives `q_len` from the scheduled token counts. Regular multi-token
batches use the common count. Packed batches use the total count and share
`cu_seqlens_q` across layers. Single-token prefill uses packed boundaries.
Decode reuses stable metadata, output and split buffers across graph replays.
The storage prepares each layer's K/V views once. Model inference selects
those retained views; gradient-enabled reference calls obtain fresh views. The cache type preserves one-token
prefill while all model calls use the same public attention entry.

## Attention tool responsibilities

| Tool | Responsibility | Ownership |
|---|---|---|
| `MmaOp` / `Mma16x8Layout` | Warp instruction, fragment sizes and lane mapping | No tensor or cache state |
| `KernelTraits` (`mma.cuh`) | Compile-time tile recipe (`HEAD_DIM`, optional asymmetric `HEAD_DIM_V`) and typed query/score/output fragments | No execution state |
| `SharedTileLayout` / `SharedFp8Layout` (`common.cuh`) | 16-byte XOR swizzled SMEM addressing for BF16/FP16 and FP8 tiles | Stateless address helpers |
| `AttentionMma` (`mma.cuh`) | Load query fragments, compute `QK^T` and `PV` (BF16/FP16 and swizzled FP8 E4M3) | Borrows typed fragments |
| `RowMask` / `VisibleKeys` (`common.cuh`) | Prepare row bounds and optional boolean mask addresses once per query tile | Immutable visibility predicate |
| `AttentionAccumulator` / `warp_split_weights` (`arith/softmax.cuh`) | Online row maxima/sums, deferred `quad_sum`, output rescaling, and zero-SMEM split-KV weight reduction | Owns per-warp row states |
| `dense.cuh` (`dense_detail`) | Self-contained BSHD dense forward kernel and launcher | Owns its tile SMEM and dispatch |
| `varlen.cuh` (`varlen_detail`) | Self-contained packed THD varlen forward kernel and launcher (2 kernels per `(D, T)`) | Owns its tile SMEM and dispatch |
| `kvcache.cuh` (`kvcache_detail`) | Self-contained paged KV append, 1-warp decode, PackGQA multi-query Split-KV, paged prefill, and combine | Owns paged loaders and split dispatch |

All GQA and MLA kernels live side-by-side under `csrc/include/kernel/attention/`
and follow the same flat, zero-boilerplate function style: no GEMM-style
`Mainloop`/`Epilogue` wrapper classes, storage structs, or policy hierarchies.
`common.cuh` holds pure-CUDA primitives shared by GQA and MLA (`SharedTileLayout`,
`SharedFp8Layout`, `decode_block_n`, `VisibleKeys`, `RowMask`, `segment_for_tile`,
alignment checks, power-of-two page-size shift, cached dynamic SMEM opt-in,
swizzled `cp.async` tile loads, `store_pair`, `smem_mma_nt` / `smem_mma_nn`,
`ASTRAI_BOOL_SWITCH`, and MLA sequence-bound resolution). `mma.cuh` provides
`KernelTraits`, `AttentionMma`, and `store_output_rows`.

For power-of-two page sizes, the paged address context computes the shift once
per request/head and reuses it in the tile loop. Other page sizes retain
integer division. Paged prefill and multi-query loaders resolve one page slot
per row on the row's lane leader and broadcast via `__shfl_sync`.

## Native launch dispatch

Pure-CUDA instantiation translation units under `csrc/attention/instantiations/`
are split by `(head_dim, dtype)` (`attn_hdim{32,64,128,256}_{bf16,fp16}.cu`,
each instantiating dense, varlen, and kvcache together) plus `kv_append.cu`.
Host `.cpp` entries (`attention.cpp`, `varlen.cpp`, `cache.cpp`) validate
tensors, pack `AttentionParams`, and dispatch through `entry.h` directly into
the mode-specific `*_inst` entry points declared in `api/native/attention_launch.h`.

For non-SplitKV causal dense/varlen prefill (`q_blocks <= 65535`), the launcher
flips the grid to `(grid_batch * kv_head, q_blocks, 1)` so longest query tiles
launch together in early waves, minimizing tail-wave imbalance. `varlen_fwd_kernel`
recomputes output coordinates after the K/V loop so `D = 128` stays within 168
registers (`3 CTAs/SM`, zero register spills).

In `kvcache.cuh`, single-token decode (`s_q == 1`, both BF16/FP16 and FP8)
skips the separate `append_kv` launch and fuses single-token persistence into
the tail tile, while interior tiles (`ti + 1 < tiles_total`) run a branchless
`load_paged_kv_cached` fast path with `SumReduction::Deferred`. Dimension-tuned
decode kernels keep all 64 decode instantiations at zero register spills:
`D <= 128` runs 1-warp `paged_decode_kernel` (`BC = 32` for non-FixedSplits
`D = 32`, `BC = 16` for `D = 64/128`); `D = 256` BF16/FP16 runs 2-warp Split-D
`paged_decode_d256_splitd_kernel` (each warp owns 128 dims, exchanging partial
scores via 34 KB SMEM with bitwise-identical float32 addition); and `D = 256`
FP8 runs 1-warp `paged_decode_d256_fp8_sq_kernel` (staging Q in 8 KB swizzled
SMEM + 16 KB 1-byte FP8 KV via `AttentionMma::scores_fp8_from_smem`).
Regular multi-token queries (`s_q > 1`, both BF16/FP16 and FP8) append via the
vectorized `append_kv_kernel` (`uint4` for aligned BF16/FP16, 8-elem `cvt_byte` +
`uint2` for FP8) and route through PackGQA Split-KV (`paged_prefill_kernel` with
`SplitKV=true`): 1-warp (`BC=16`) when `q_len * (q_head / kv_head) <= 16` and
4-warp (`BC=16/32`) otherwise, falling back to Split-Q prefill when Q parallelism
already saturates the GPU.

The split heuristic uses the FlashAttention-2 wave-efficiency rule: select the
smallest eligible split count within 85% of the best estimated efficiency, up
to 128, targeting 4 CTAs/SM for 1-warp decode (`D <= 128` and `D = 256` FP8)
and 2 CTAs/SM for 2-warp `D = 256` BF16/FP16 Split-D decode.
The grid reserves slots from the page-table capacity using `decode_min_block_n`.
Inside a CUDA Graph, each request computes its active partition strictly from
`(head_dim, live_length)` via `decode_block_n` (`64` for `D <= 64`, `64` for
`D <= 128, S < 2048` and `128` for `S >= 2048`, `32` for `D = 256`) — never
from batch size or graph width — preserving bitwise output invariance across
graph capacities and batch slots.

Split partials are FP32, stored via 64-bit `float2` writes and indexed by
`(request, query position, Q head, split)`. `csrc/attention/entry.h` owns the
shared `SplitWorkspace`, `validate_split_buffers`, and `alloc_split_workspace`
helpers reused by both `cache.cpp` and `mla.cpp`. `split_kv_combine_kernel`
runs `head_dim` threads with zero shared memory and zero CTA barriers: single
partials normalize directly, two partials use the online recurrence, and larger
merges compute weights via `warp_split_weights` (`arith/softmax.cuh`) and
accumulate across splits through warp shuffles.

### Paged decode performance

L2-flushed single-layer GQA Paged Decode on RTX 5090 (BF16/FP8, CUDA 13.0,
`sm_120`, DRAM copy roofline 1,461.8 GB/s) vs baseline `07f443f`:

| Shape | Baseline (us) | Optimized (us) | Speedup | Bandwidth (GB/s) |
|---|---:|---:|---:|---:|
| `B=1, S=512, H=32/8, D=128` (BF16) | 22.5 | 14.3 | 1.57× | 146.3 |
| `B=1, S=2048, H=32/8, D=128` (BF16) | 22.5 | 18.4 | 1.22× | 455.1 |
| `B=1, S=32768, H=32/8, D=128` (BF16) | 114.7 | 104.4 | 1.10× | 1,285.4 |
| `B=1, S=131072, H=32/8, D=128` (BF16) | 399.3 | 366.6 | 1.09× | 1,464.5 |
| `B=1, S=8192, H=32/32, D=128` (MHA) | 112.1 | 98.3 | 1.14× | 1,365.3 |
| `B=1, S=32768, H=32/8, D=64` (BF16) | 67.6 | 55.3 | 1.22× | 1,213.6 |
| `B=1, S=8192, H=16/4, D=256` (BF16) | 53.2 | 36.9 | 1.44× | 910.2 |
| `B=1, S=32768, H=16/4, D=256` (BF16) | 116.7 | 102.4 | 1.14× | 1,310.7 |
| `B=1, S=32768, H=32/8, D=128` (FP8) | 113.7 | 57.3 | 1.98× | 1,170.3 |
| `B=8, S=8192, H=32/8, D=128` (FP8) | 123.4 | 108.5 | 1.14× | 1,236.5 |
| `B=1, s_q=4, S=32768, H=32/8, D=128` (BF16) | 288.3 | 102.4 | 2.81× | 1,310.7 |
| `B=4, s_q=4, S=8192, H=32/8, D=128` (BF16) | 249.9 | 118.8 | 2.10× | 1,130.2 |
| `B=1, s_q=4, S=32768, H=32/8, D=128` (FP8) | — | 61.4 | — | 1,092.3 |

Follow-up 4-dimension verification on RTX PRO 6000 Blackwell (188 SMs, 1,452.3 GB/s
DRAM roofline, 256 MB L2 flush, vs `ea7251f`):
- `D = 256` BF16 Split-D decode (`STACK: 0`): `B=1 S=2048` `22.5 -> 19.5 us` (`1.16×`),
  `B=1 S=8192` `46.1 -> 36.9 us` (`1.25×`), `B=8 S=8192` `207.9 -> 201.7 us` (`1,331 GB/s`),
  `B=16 S=4096` `217.1 -> 206.8 us` (`1.05×`).
- `D = 256` FP8 `sQ` decode (`STACK: 0`): `B=1 S=32768` `62.5 -> 60.4 us` (`1.03×`),
  `B=8 S=8192` `116.7 -> 114.7 us` (`1,170 GB/s`).
- `D = 128` causal varlen (`168 regs, 3 CTAs/SM, STACK: 0`): `B=1 S=4096` `453.7 -> 425.2 us`
  (`1.07×`), `B=1 S=8192` `1,770.6 -> 1,660.8 us` (`1.07×`, beating Torch SDPA `1,675.8 us`).
- `D = 32` `BC = 32` decode (`STACK: 0`): `B=1 S=32768` `36.9 -> 35.8 us` (`1.03×`).

Historical end-to-end CUDA Graph decode latency of the BF16 2B model on RTX 5090
(16-token cache pages, 16-token decode tile, up to 128 adaptive splits):

| History | Batch | Main `914be12c` (ms/step) | `ee0478c7` (ms/step) | Candidate / main |
|---:|---:|---:|---:|---:|
| 2K | 1 | 3.751 | 3.907 | 1.041× |
| 16K | 1 | 4.910 | 4.296 | 0.875× |
| 16K | 4 | 7.152 | 7.505 | 1.049× |
| 16K | 8 | 9.596 | 9.811 | 1.022× |
| 128K | 1 | 14.138 | 9.044 | 0.640× |

## Gated DeltaNet reference path

Set `attention.default_type` to `"gdn"` for a model whose layers all use
the differentiable Gated DeltaNet reference module. A minimal autoregressive
attention section is:

```json
{
  "attention": {
    "default_type": "gdn",
    "num_heads": 16,
    "num_kv_heads": 4,
    "gdn": {
      "num_key_heads": 16,
      "num_value_heads": 32,
      "key_head_dim": 128,
      "value_head_dim": 128,
      "conv_kernel_size": 4
    }
  }
}
```

For a hybrid decoder, `attention.layers` lists the type for each layer using
`"gdn"` or `"gqa"`. Its length must equal `num_hidden_layers`.

During training, an unpacked batch without padding passes no mask. GQA uses
the causal backend path and GDN's recurrence is causal by construction.
A boolean right-padding mask is passed as `[batch, seq]`. The model prepares
one mask per attention type: a causal query/key mask for GQA or MLA, and the
original two-dimensional padding mask for GDN. The same mask is reused by
layers of that type. Packed batches use a four-dimensional document-boundary
mask for softmax attention. GDN resets its recurrent and convolution states at
document boundaries, but it takes those boundaries as `cu_seqlens` rather than
that mask; the model still rejects a four-dimensional document mask on GDN. Pass
`cu_seqlens` to the GDN forward/prefill calls to train or prefill packed
documents.

The GDN head counts and dimensions default to `attention.num_heads` and
`hidden_size / attention.num_heads` when omitted. Key heads are repeated across
value heads and must divide the value-head count. The module applies causal
depthwise local convolution and L2-normalizes query/key vectors without RoPE,
then updates a per-batch, per-value-head state with decay followed by the
delta-rule write. A per-head gated RMSNorm is applied to the recurrent output
before projection:

```text
S_t = decay_t * S_(t-1)
     + beta_t * k_t * (v_t - S_(t-1) * decay_t * k_t)^T
o_t = q_t^T * S_t
```

Parameterization follows the Qwen reference: `decay = exp(-exp(A_log) *
softplus(a + dt_bias))` with `A = exp(A_log) ~ U(0, 16)` and `dt_bias = 1`, the
convolution is a single depthwise pass over the concatenated q/k/v with
`bias=False`, the output gate is `silu`, and `q` is scaled by `1/sqrt(K)` after
normalization.

## GDN operators (training and inference)

`astrai/extension/gated_deltanet/` exposes one Python entry over the one rule::

    gdn(query, key, value, g, beta, *,
        initial_state=None, output_final_state=False,
        chunk_size=64, cu_seqlens=None)

Rank-4 dense tensors use the chunked operator, rank-4 with `cu_seqlens` selects
the packed-document path, and rank-3 `[B, H, D]` tensors are a single decode
step (which requires `initial_state` and always returns its next state). The
legacy `gdn_chunk`, `gdn_step` and `gdn_chunk_varlen` wrappers remain available
for callers that need their stage-level signatures. Training uses the chunked
operator; the other two exist to check it and to run inference:

| Operator | Sequential steps | Used by |
| --- | --- | --- |
| `chunk_gated_delta_rule` | `O(T/chunk_size)`, matmuls inside a chunk | training, `GDN.prefill` |
| `recurrent_gated_delta_rule` | `O(T)`, one step per token | agreement reference |
| `recurrent_gated_delta_rule_step` | single token | `GDN.decode_step` |

Both the chunked path and the decode step are served by the same extension
family (`astrai/extension/gated_deltanet/`, family `gdn`), so either form is
served by the CUDA kernels or by the float32 reference depending on the
selection and the tensors. The full-sequence recurrent entry stays in the model
layer, because it is the definition both are checked against rather than an
implementation to choose between.

Chunk size defaults to 64 (the kernel convention) and any positive value must
give the same result; the operator is checked against the per-token path at 16,
32, 64 and 128. Causality comes from the lower-triangular decay mask, so the
intra-chunk tensors are `[B, H, T/chunk_size, chunk_size, chunk_size]` — linear
in `T`, never `T x T`.

Interface contract:

- `chunk`/`recurrent` take `[B, T, H, D]` q/k/v and `[B, T, H]` gates, and
  return `[B, T, H, V]`. `_step` takes a single token as `[B, H, D]` / `[B, H]`.
- The state is `[B, H, K, V]` float32 in all three, starting at zeros (or an
  explicit `initial_state`). Packed calls use one state per document,
  `[B, docs, H, K, V]`, and accept an initial state of the same shape. Its shape
  does not depend on the number of steps, so decode memory is constant in the
  history length.
- All math is float32 internally; outputs are cast back to the input dtype.
- Training accepts right padding because no later valid token can observe a
  padded update; outputs at padded positions are zeroed. Prefill does not
  accept padding when returning a state for continued decoding.

`GDN.prefill` and `GDN.decode_step` carry a `GDNState` (convolution window plus
recurrent matrix) and are validated to reproduce the training forward token for
token. Cached inference routes through slot-indexed `RecurrentStateStorage`
attached to `PrefillKVCache` / `DecodeKVCache` (`GDN._forward_cached`).
Packed documents are supported through `cu_seqlens`. The fused CUDA path builds
per-document chunk metadata on device and indexes the packed token axis directly;
a segment's state never sees the token before it. Token intermediates stay
packed, there is no `documents x longest` padding, and the model's packed
convolution runs as one halo-buffered depthwise pass rather than a per-document
Python loop. Unsupported dtypes or head/chunk sizes fall back to the Torch
padded implementation.

Numerical agreement: the chunked and per-token paths agree to ~1e-6 absolute in
float32 on these shapes, and their input gradients agree to ~1e-4.

The intra-chunk UT transform is one batched `torch.linalg.solve_triangular` call
rather than a per-row forward substitution, so the sequential depth lives inside
cuBLAS instead of the autograd graph. This PyTorch reference path supports
right-padding masks in training, rejects non-right padding, and does not yet have
a paged state pool or ReplaySSM-style decode bandwidth reduction.


## Gated DeltaNet CUDA kernels

`csrc/gated_deltanet/` holds the GDN kernels (pure CUDA, built into module
`gated_deltanet`). The Torch-side operator surface is exactly two registered
operators, `gated_deltanet_fwd` and `gated_deltanet_bwd`; the public Python
entries stay `gdn_chunk` and `gdn_step`. `gated_deltanet_fwd` carries a mode:
preparation (`mode=0`), fused chunk forward with its C++ autograd Function
(`mode=1`), and the single-token step (`mode=2`). Decode is not a separate
operator.

The bf16 CUDA chunk path (`_cuda_chunked` under the `gdn` family) runs the whole
chunked training operator — normalisation, gate scan, WY transform, chunk
recurrence, output and every backward stage — inside the compiled module. It
requires the layer's projection layout (`[B, T, H, D]` with the token axis
contiguous), head dim 128, fp32 gates and a 64-token chunk. Sequences whose
length is not a multiple of 64 are padded with inert rows (`beta = 0`, `g = 0`)
and the output is sliced back; the padding neither decays nor writes into the
state, so the float32 final state stays exact (forward and backward both work).
Anything outside those conditions falls back to the float32 Torch body (and
forward-only chunk widths 128/256 keep using the preparation kernel plus that
shared body).

The same operator has a packed mode selected by the optional `cu_seqlens` tensor
on `gated_deltanet_fwd`. A small metadata kernel turns the device-side offsets
into per-document chunk prefixes and per-chunk token starts/valid row counts;
no host synchronization over offsets is needed. Packed token intermediates stay
`[B, H, T, D]` (only chunk-indexed workspaces use the upper-bound chunk count),
partial chunks zero-fill their shared tiles, the recurrence grid includes the
document axis, and the backward stages follow the same chunk view. Packed
initial/final states are `[B, docs, H, K, V]`. The C++ autograd Function saves
`cu_seqlens`; the legacy `gated_deltanet_bwd` surface is unchanged. The model's
packed convolution scatters each document's halo/carry window and concatenated
tokens into one buffer, applies one depthwise convolution, and gathers the token
outputs/windows on device, so it adds no Torch operator and no per-document
Python loop.

The kernels mirror FLA's chunked gated delta rule algorithm
(see `gated_deltanet_chunk_fwd.cu` / `gated_deltanet_chunk_bwd.cu`):

| Stage | Kernel | Math |
| --- | --- | --- |
| prep | `gated_deltanet_fwd` | transpose to head-major, L2-normalise q/k, chunk-local gate cumsum |
| transform | `wy_fwd_kernel`, `wu_fwd_kernel` | `A = beta*K@K^T` (ungated + gated), `(I+A)^-1`, `w = Aw@(beta K)`, `u = Au@(beta V)` |
| recurrence | `fwd_h_kernel` | `v_new = u - (w e^G) @ h`, `h' = e^{G_last} h + (k e^{G_last-G})^T v_new` |
| output | `fwd_o_kernel` | `o = scale * ((q e^G) @ h + A_fwd @ v_new)` |
| backward | `bwd_dv_local`, `bwd_dhu`, `bwd_dqkwg`, `wy_bwd`, `bwd_prep`, `bwd_gates` | reverse pass in the same decomposition |

All matrix tiles use the `mma.sync.m16n8k16` bf16 atom with fp32 accumulation
(`gdn_mma.cuh`); the per-chunk triangular inverse is solved column-wise in fp32
shared memory before the inverse is stored in bf16, matching the reference's
bf16 inverse rounding. The recurrence is sequential per `(b, h)` with the value
columns tiled at 16/32/64 (chosen from `batch * heads` to keep about 64 blocks in
flight) so the state stays in fp32 tiles while the sequential part still fills the
GPU. Backward recomputes the prepared tensors and the forward `h`/`v_new`
workspace (FLA's recompute strategy) from the saved raw inputs plus `Aw`/`Au`, so
it does not retain per-chunk state history from the forward pass. A single C++
autograd Function wraps the fused chunk forward under `gated_deltanet_fwd`; the
public Python surface stays at `gdn_chunk` / `gdn_step`. Single-token decode is
composed in the model from `gdn_step` (which reaches the step mode of the same
forward operator) and the model's projection/convolution/gate/norm layers. `initial_state` gradients are produced by the reverse
recurrence and `final_state` is returned as float32 in every case.

### `gated_deltanet_fwd`: preparation

The preparation kernel inserts the layout work and gate scan as the first stage
of the fused chunk call (and is also exposed for the legacy Torch body). The
layer hands over the projection layout `[B, T, H, D]` — head-dim outer, *token
inner* — so transposing to head-major is a real transpose, not a relabelling.
The kernel reads the source tile with the token axis coalesced, stages it in
shared memory, normalises q/k down each token column, and writes head-major;
the gate scan is a second launch (a chunk-wide Hillis-Steele scan, one block per
`(b, h, chunk)`). Two traps this kernel produced, both worth keeping:

- **The batch stride is not `H * D * T`.** q/k/v are slices of one concatenated
  convolution buffer (channels = q + k + v), so their batch stride spans all
  three. Assuming `H * D * T` is invisible at batch 1 — `stride(0)` is unused when
  `size(0) == 1` — and silently wrong from batch 2 on. The strides now come from
  the caller.
- **A scan needs a barrier before its first read.** Writing shared memory and
  immediately reading a neighbour without `__syncthreads()` between races; it
  showed up as a 2% relative error in the gate rather than as garbage, because the
  stale values were usually close.

### Single-token decode (`gated_deltanet_fwd` mode 2)

There is no separate layer-level decode operator. `gated_deltanet_step` is
reached through `gated_deltanet_fwd`'s step mode (and the Python `gdn_step`
entry); it folds the L2 norms, `1/sqrt(K)` scale and the fp32 delta-rule update
into one launch, with state read once and written once. The model layers
(projections, causal convolution, gate computation, gated norm and output
projection) run in the model around that operator, so decode is a composition
rather than a second fused operator. It is forward-only and fp32-state.

The decode benchmark is roughly 0.62 ms for the composed model path (the
single-token step mode itself is only a few microseconds; projections, conv,
gates and norms dominate the layer's decode wall clock).

### `gated_deltanet_step`: single-token step kernel

The step kernel is the internal kernel behind `gated_deltanet_fwd` mode 2. For
callers that already hold normalised q/k/v tokens and a recurrent state it is a
single launch: one tile of value columns per block, state read once and written
once. It is forward-only and fp32-state; the Python entry remains `gdn_step`.

### `gated_deltanet_bwd`: legacy output-stage backward

The original reference output-stage kernel (`gated_deltanet_bwd`) is kept for
callers/tests that exercise the Torch-body decomposition directly; the fused
chunk operator's reverse pass lives in `gated_deltanet_chunk_bwd.cu` and is
checked against autograd of the full Torch reference.

## Multi-head Latent Attention (MLA)

MLA training and inference operators live alongside GQA inside the unified
`attention` package and compiled module (`astrai/extension/attention/mla.py`,
`csrc/attention/mla.cpp`, `_C_attention`), exposing FlashMLA-aligned Python
interfaces backed by native CUDA kernels and PyTorch reference fallbacks:

| Python API | Native `torch.ops.astrai` | Role |
|---|---|---|
| `flash_attn_varlen_func` / `_qkvpacked_` / `_kvpacked_` (`FlashAttnVarlenFunc`) | `mla_varlen_fwd` / `mla_varlen_bwd` | Asymmetric-head-dim (`head_dim_qk != head_dim_vo`) varlen/fixed-len training forward & backward (MHA + GQA) |
| `mla_attention` | routes to `FlashAttnVarlenFunc` on CUDA BF16/FP16 (`mask=None`) | BSHD and ragged MLA attention with Torch SDPA fallback |
| `flash_mla_with_kvcache` (`mla_with_kvcache`) + `FlashMLASchedMeta` / `get_mla_metadata` | `mla_with_kvcache` | Multi-batch dense paged decode over shared single-head latent cache (`[num_pages, page_size, 1, head_dim_k]`), returning `(out, softmax_lse)` |

### Native contracts and launchers

MLA mirrors GQA's thin-Python ownership model: `astrai/extension/attention/mla.py`
performs only minimal backend capability routing and Torch reference fallbacks,
while `csrc/attention/mla.cpp` (sharing `check_positive_scale`, `SplitWorkspace`,
`validate_split_buffers`, and `alloc_split_workspace` from `entry.h`) owns all
CUDA tensor shape/stride/bounds validation (`TORCH_CHECK_VALUE` / `TensorCheck`),
output tensor creation (`mla_varlen_fwd -> (out, lse)`, `mla_varlen_bwd -> (dq, dk, dv)`),
and compact scratch allocation. MLA keeps GQA's `AttentionParams` untouched
(zero layout drift on GQA SASS), shares Layer 1 primitives (`common.cuh`,
`arith/softmax.cuh`, `mma.cuh`, `entry.h`), and defines two dedicated pure-C++
PODs in `csrc/include/api/native/attention.h` alongside symmetrical `_inst`
launchers in `attention_launch.h`:

- **`MlaVarlenParams`** → `launch_mla_varlen_fwd_inst<HeadDimQK, HeadDimVO, Dtype>`
  and `launch_mla_varlen_bwd_inst<HeadDimQK, HeadDimVO, Dtype>` instantiated for
  `(64, 64)`, `(96, 64)`, `(128, 64)`, `(128, 128)`, and `(192, 128)` in BF16
  and FP16 (`csrc/attention/instantiations/mla_{prefill,bwd}_{bf16,fp16}.cu`):
  - **Forward (`mla_prefill.cuh`)**: Composes `KernelTraits<HeadDimQK, 32, 4, 2, T, HeadDimVO>`,
    `AttentionMma<Traits>`, `AttentionAccumulator<Traits>::update_softmax<SumReduction::Deferred>`,
    `VisibleKeys<IsCausal>`, `load_swizzled_tile`, `store_pair`, and `ASTRAI_BOOL_SWITCH`.
    Uses PackGQA (packing up to `G = q_head / kv_head` query heads per KV head tile)
    and wave-balanced causal scheduling (`grid(batch * kv_head, q_blocks, 1)`),
    supporting arbitrary outer strides (zero-copy `qkvpacked`/`kvpacked`) and
    natural-log `lse` in `[q_head, total_qo]` layout (`stride(0) == 1`).
  - **Backward (`mla_bwd.cuh`)**: Three-stage FlashAttention-2 Tensor Core
    backward: vectorized `preprocess` ($D_i = \sum_d O_{i,d} dO_{i,d}$) fused
    with `float4` zero-initialization of `dq_acc` (eliminating `cudaMemsetAsync`),
    8-warp 4×2 mainloop (`kBM=64, kBN=64`) composing `smem_mma_nt`/`smem_mma_nn`
    over zero-padding swizzled `sP`/`sdS` (both `[kBN, kBM]` with packed 32-bit
    `STS.32` writes, 96.5 KB opt-in SMEM), `cp.async` overlap during `dQ`,
    staggered `kv_rot` query-block traversal, branchless full-tile fast path,
    hardware L2-aware causal `wave_y` (`batch * kv_head <= kv_blocks` and
    `qdo_bytes <= 7/8 * device_facts().l2_bytes`), SM90+ 64-bit vectorized
    `red.relaxed.gpu.global.add.v2.f32` (`atomic_add_f32x2`), and vectorized
    `convert_dq` with folded `p.scale`. Scratch buffers (`dq_acc` and `delta`) are
    sized by actual packed `total_qo` rather than `batch * max_seqlen`.
  - **Torch fallback**: `_torch_varlen_func` validates `cu_seqlens` and delegates
    to `torch.nn.attention.varlen.varlen_attn(..., return_aux=AuxRequest(lse=True))`
    (padding `V` to `head_dim_qk` when `head_dim_vo < head_dim_qk`), with a
    minimal generic fallback sharing `_safe_softmax_probs` for CPU, FP32,
    zero-length segments, or `q_len > kv_len` causal rows.
- **`MlaDecodeParams`** → `launch_mla_kvcache_inst<Dtype>` (`mla_decode.cuh`,
  reusing `SplitAllocHook` and `SplitWorkspace`):
  - Accepts 4D `q` (`[batch, s_q, q_head, head_dim_k]`), supporting single-token
    decode and multi-token causal decode, `enable_batch_invariant`
    (`num_splits = 1`), reusable `o_part`/`ml_part` split buffers (whose capacity
    clamps the split ceiling), and optional zero-sync in-place `new_latent`
    append (`s_q == 1`, 100% CUDA Graph compatible).
  - Organizes tile schedules as named `MlaDecodeCfg` presets (`CfgV64_Small`,
    `CfgV128_Small`, `dispatch_q_bucket`, `CfgV512_H16`, `CfgV512_H32`,
    `CfgV512_H32S`, `CfgV512_H64`) dispatched through a flat `launch_decode<T, Cfg>`
    with dynamic `device_facts().smem_max` verification.
  - Uses zero-padding XOR-swizzled `sKV` (`SharedTileLayout<64>`, `ld % 64 == 0`,
    zero bank conflicts on `QK^T` and `PV`), Split-K `QK^T` + Split-V `PV` with
    `Q` held in registers (zero `sQ`/`sP` SMEM), lane-ordered `float4` `sS`
    reduction, deferred online softmax via `AttentionAccumulator<SumReduction::Deferred>`,
    wave-aligned `choose_num_splits` up to 256 splits, and a cooperative
    1-warp/4-warp vectorized `mla_split_combine_kernel` reusing `warp_split_weights`
    (`STACK: 0, LOCAL: 0` across all 138 MLA kernels).
  - Model decode (`MLA._forward_decode_cache`) computes absorbed queries via
    zero-copy strided views (`split_kv_b_projection(..., contiguous=False)` via
    `_split_kv_b_views()`) and BF16/FP16 `torch.bmm` + `apply_rotary_emb`,
    attends directly over paged `LatentStorage` via `flash_mla_with_kvcache`
    (reusing `kv_cache.o_part` / `ml_part`), falls back cleanly when an explicit
    `attn_mask` or `use_qk_norm` is active, and projects outputs via BF16/FP16 `torch.bmm`.

### RTX 5090 performance highlights (BF16, CUDA 13.0, `sm_120`)

Measured against PR #186 baseline `a94eb8b` on RTX 5090 (practical BF16 GEMM peak
217.5 TFLOP/s, DRAM copy bandwidth 1,461.8 GB/s):

| Workload | Shape | Baseline (`a94eb8b`) | Optimized | Speedup |
|---|---|---:|---:|---:|
| MLA Paged Decode (L2-flushed) | `B=1, H=16, S=65536, D=576/512` | 334.8 us (225.6 GB/s) | 77.8 us (970.6 GB/s) | 4.30× (7.61× vs Torch) |
| MLA Paged Decode (L2-flushed) | `B=8, H=128, S=8192, D=576/512` | 398.3 us (195.2 GB/s) | 163.8 us (474.4 GB/s) | 2.43× (4.76× vs Torch) |
| MLA Paged Decode (L2-flushed) | `B=16, H=128, S=4096, D=576/512` | 403.5 us (198.2 GB/s) | 163.8 us (488.0 GB/s) | 2.46× (4.68× vs Torch) |
| MLA MTP Causal Decode | `B=4, s_q=4, H=128, S=8192, D=576/512` | 730.1 us | 285.7 us | 2.56× (7.11× vs Torch) |
| MLA Varlen Training (F+B, causal) | `B=1, S=4096, H=32/32, D=128/128` | 3.592 ms | 2.764 ms (195.0 / 166.7 TF) | 1.30× (1.01× vs Torch) |
| MLA Varlen Training (F+B, causal) | `B=2, S=2048, H=32/8, D=192/128` (GQA) | 2.986 ms | 2.012 ms (186.9 / 142.8 TF) | 1.48× (1.40× vs Torch) |
| MLA Varlen Training (F+B, causal) | `B=1, S=8192, H=32/32, D=192/128` | 17.006 ms | 13.747 ms (209.5 / 173.7 TF) | 1.24× (1.22× vs Torch) |
| MLA Skewed Packed Bwd Peak VRAM | 32 docs (`1×4096 + 31×132`), `H=32` | 3,425.8 MB | 514.7 MB | 6.66× lower |
| E2E `MLA` Layer Decode (CUDA Graph) | `B=1, H=16, S=8192` / `B=8, H=128, S=4096` | 106.5 / 528.4 us | 69.6 / 393.2 us | 1.53× / 1.34× |
| GQA Dense Causal Prefill (`cuda`) | `B=2, S=2048, H=32/8, D=128` | 0.397 ms (173.0 TF) | 0.325 ms (211.6 TF) | 1.22× (1.44× vs Torch) |
| GQA Dense Causal Prefill (`cuda`) | `B=1, S=4096, H=32/8, D=128` | 0.734 ms (187.3 TF) | 0.632 ms (217.3 TF) | 1.16× (1.34× vs Torch) |

## FP8 (E4M3) Paged KV Cache

`attention_with_kvcache` accepts `float8_e4m3fn` `k_cache` and `v_cache` along
with optional scalar `k_scale` and `v_scale` (default `1.0`), halving KV cache
memory while keeping `q`, `k_new`, `v_new`, and output in BF16/FP16:

- Single-token decode (`s_q == 1`) skips the separate append launch and fuses
  16-element E4M3 quantization + `uint4` cache persistence directly into
  `load_paged_kv_decode_tail`; multi-token queries (`s_q > 1` / varlen) use the
  vectorized `append_kv_kernel<T, true>` (`cvt_byte` + `uint2` stores) and
  PackGQA Split-KV.
- Paged FP8 tiles stage into 1-byte `uint8_t` shared buffers (halving SMEM vs
  BF16/FP16) via 16-byte XOR-swizzled `cp.async<16>` (`SharedFp8Layout`).
- `AttentionMma::scores_fp8` reads conflict-free swizzled `uint16_t` pairs and
  `values_fp8` loads transposed tiles via `ldmatrix_x2_lane<true>` +
  `__byte_perm` + `__shfl_sync`, dequantizing E4M3 pairs in registers with PTX
  `cvt.rn.f16x2.e4m3x2`; `k_scale` folds into `p.scale` and `v_scale` folds
  into the output normalization (`p.v_scale / l`).
