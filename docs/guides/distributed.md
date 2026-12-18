# Distributed Training

The `--dp_mode` setting selects the data-parallel gradient-sync strategy: **single GPU** (`none`), **replicated with gradient all-reduce** (`ddp`), or **sharded** (`fsdp`), plus **Context Parallel** (`--cp_size`) as an orthogonal sequence-sharding dimension for long-context pretraining. This guide covers when to use each, how to launch multi-GPU training, and how gradient accumulation works.

## Contents

- [Quick Start](#quick-start)
- [DP Modes](#dp-modes)
- [Context Parallelism](#context-parallelism)
- [Tensor Parallelism](#tensor-parallelism)
- [Pipeline Parallelism](#pipeline-parallelism)
- [Gradient Accumulation](#gradient-accumulation)
- [Process Launching](#process-launching)
- [NCCL Troubleshooting](#nccl-troubleshooting)
- [Checkpoint Saving](#checkpoint-saving)
- [Total Steps Calculation](#total-steps-calculation)
- [CLI Parameters](#cli-parameters)

## Quick Start

### Single GPU

```bash
python scripts/tools/train.py \
    --train_type=sft \
    --param_path ./params \
    --data_root_path ./dataset \
    --dp_mode=none \
    --dp_size=1 \
    --batch_per_device=4 \
    --grad_accum_steps=8
```

### Multi-GPU DDP (4 GPUs)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
python scripts/tools/train.py \
    --train_type=sft \
    --param_path ./params \
    --data_root_path ./dataset \
    --dp_mode=ddp \
    --dp_size=4 \
    --batch_per_device=4 \
    --grad_accum_steps=8
```

### Multi-GPU FSDP (4 GPUs)

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
python scripts/tools/train.py \
    --train_type=sft \
    --param_path ./params \
    --data_root_path ./dataset \
    --dp_mode=fsdp \
    --compute_dtype=float32 \
    --dp_size=4 \
    --batch_per_device=4 \
    --grad_accum_steps=8
```

`--dp_mode` defaults to `fsdp`, but precision must match the layout.
The current master-weight wrapper does not support DTensor parameters.
Use FP32 compute parameters for FSDP as above; default BF16 compute with FP32
masters is intended for replicated none/DDP execution. See
[precision restrictions](../developer/trainer/configuration.md#optimizer-precision).

## DP Modes

| Mode | `--dp_mode` | Param Layout | Memory | When to Use |
|------|-------------------|--------------|--------|-------------|
| Single GPU | `none` | Full, replicated | Highest | Small models, DPO/GRPO, debugging |
| DDP | `ddp` | Full, replicated | High | Most multi-GPU training |
| FSDP | `fsdp` | Sharded (DTensor) | Lowest | Large models that don't fit in single GPU |

### NoneExecutor

No wrapping. The model runs as-is on a single device. Trainer accumulates
microbatch gradients and calls the real optimizer and scheduler at each planned
update boundary. Checkpoint saving is a plain `state_dict()` call.

### DDPExecutor

Each rank holds a full model replica. The default BF16 compute / FP32-gradient
path accumulates and asynchronously all-reduces persistent main-gradient buckets.
With native gradients, the executor uses PyTorch DistributedDataParallel.
See [gradient accumulation](../developer/trainer/configuration.md#gradient-accumulation)
for the supported layouts.

Non-final microbatches suppress synchronization; the final backward synchronizes
the accumulated gradients through the selected path.

### FSDPExecutor (FSDP2 / `fully_shard`)

Uses PyTorch's FSDP2 per-module API (`torch.distributed.fsdp.fully_shard`). By default, decoder layers are sharded before their parent; direct children
are also wrapped. `executor_kwargs.layerwise: false` keeps coarse child wrapping.
Parameters become `DTensor`s distributed across ranks. No `FlatParameter`, original parameter names are preserved.

Key differences from DDP:
- **Lower memory**: parameters are sharded, not replicated.
- **Custom grad norm**: PyTorch `get_total_norm` produces the distributed norm from DTensor gradients;
the executor materializes that scalar without a second manual all-reduce.
- **Collective checkpoint ops**: `unshard()` and `full_tensor()` are collective — all ranks must call them even though only rank-0 saves. The executor handles this via `dist.barrier()` in `checkpoint_context`.
- **Root skipped**: the executor wraps layers and children, but not the root model due to an `ABC + Generic[T]` MRO incompatibility.

## Context Parallelism

Context parallelism (`--cp_size`) shards the **sequence** dimension across a group of contiguous ranks — orthogonal to DDP/FSDP, which shard the batch and the parameters. It targets long-context pretraining where activation memory scales with `batch × seq_len` and a single rank cannot hold the window.

```bash
export CUDA_VISIBLE_DEVICES=0,1
# Context parallelism requires the Torch SDPA attention implementation.
ASTR_OPS=attention=torch python scripts/tools/train.py \
    --train_type=seq \
    --param_path ./params \
    --data_root_path ./dataset/cached \
    --dp_mode=ddp \
    --dp_size=1 \
    --cp_size=2 \
    --window_size=32768 \
    --batch_per_device=1 \
    --grad_accum_steps=8
```

How it works:

- The world decomposes as `dp × pp × cp × tp` (`astrai/parallel/comm/topology.py`); cp requires `tp_size == 1` for now. Ranks in one cp group consume the **same** batches — the data sampler shards over dp groups only — and each rank holds a contiguous slice of every sequence.
- All per-token computation (norms, projections, MLP, RoPE) runs locally on plain tensors. Only attention crosses ranks: the training forward routes through torch SDPA, which `torch.distributed.tensor.experimental.context_parallel` replaces with ring attention inside the loss computation (`astrai/parallel/runtime/cp.py`). The custom CUDA attention kernels and FlashAttention do not participate and CP fails loudly if they are active — `set_op("attention", "torch_native")`.
- Strategies stay CP-oblivious: seq/sft implement the token-mean two-phase protocol (`forward_tokens` + `reduce_loss` in `_CEStrategy`), and `CPState.evaluate_token_mean` drives them inside `GradAccumSchedule` — it shards the batch buffers between the phases and rescales the local reduction to the global mean (`CPState.mean_loss`: the true mean for logging, the cp-scaled loss for backward so DDP/FSDP's averaged gradient reduce reproduces the single-device gradient).
- Weights, optimizer state, and checkpoints are untouched — CP shards activations only.

Constraints (enforced with explicit errors at launch):

- `--train_type` of `seq` or `sft` — i.e. strategies declaring a token-mean loss reduction (`LossReduction.TOKEN_MEAN`); sequence-level strategies are refused at launch. SFT requires one document per row (no packing): the doc-boundary attention mask cannot ride the ring attention kernels, so `SFTStrategy.shard_spec` rejects packed batches. RL strategies (dpo/grpo/online_*) additionally need cross-shard logprob handling plus a context-parallel rollout path and stay unsupported.
- `--dp_mode` must be `ddp` or `fsdp` (unsynchronized cp peers would hold gradients of different slices).
- Requires a flash/cuDNN SDPA kernel — train in bf16. The mem-efficient kernel's logsumexp layout breaks the ring's partial-attention merge, so `CPState.shard` restricts SDPA to flash/cuDNN and rejects others.
- MoE is not supported yet (the load-balance aux loss would be computed per sequence slice).
- Head-tail causal load balancing is disabled (`_cp_options.enable_load_balance = False`): with contiguous chunks, later ranks do more cross-chunk attention work, but the math is exact. The balanced path produced incorrect losses when it was evaluated and is revisited when upstream fixes land.

## Tensor Parallelism

Tensor parallelism (`--tp_size`) shards the **feature** dimension across a group of contiguous ranks — model parallelism inside a layer, orthogonal to DDP/FSDP (batch and parameters) and CP (sequence). It targets the case where a single layer's projections dominate activation or weight memory.

```bash
export CUDA_VISIBLE_DEVICES=0,1
python scripts/tools/train.py \
    --train_type=seq \
    --param_path ./params \
    --data_root_path ./dataset/cached \
    --dp_mode=fsdp \
    --compute_dtype=float32 \
    --dp_size=1 \
    --tp_size=2 \
    --batch_per_device=4 \
    --grad_accum_steps=8
```

How it works:

- `astrai/parallel/runtime/tp.py` shards the one operator that carries weights: `Linear`. A plan maps module keys (fnmatch patterns over `named_modules()`) to split styles — `colwise` chunks the weight along dim 0 (attention q/k/v over heads, MLP up/gate over ffn channels; each rank computes its own output features, no communication) and `rowwise` chunks along dim 1 (attention o_proj, MLP down; each rank computes a partial sum, one all-reduce ends the forward).
- Everything between a colwise and a rowwise projection is per-feature elementwise (RoPE per head, SiLU per channel, norms over the fully reduced hidden), so the model code between the two ends of a shard never observes the split. The `lm_head` and the embedding stay replicated.
- Communication rides megatron-style autograd functions: rowwise all-reduces on forward and passes gradients through; colwise passes the forward and all-reduces gradients on backward.
- Every rank evaluates the **full** loss (the hidden state is whole at each rowwise boundary), so a rank's gradient on its own shard is already the exact single-device gradient — no loss rescaling. DDP/FSDP gradient sync is forced onto the dp group: tp peers hold different shards, and a world-group default would all-reduce unrelated shards together.
- Sharding happens after the full weights load and before the executor wraps and builds the optimizer (`context/builder.py`); the shard is final, never restored. A tp=2 test pins forward logits/loss and gradients exactly against the single-device run.

Constraints (enforced with explicit errors at launch):

- `--tp_size > 1` cannot be combined with `--cp_size > 1` — the ring-attention patch and head-sharded projections interact on the SDPA inputs and the combination is unverified.
- MoE is refused (expert dispatch and the per-token aux loss assume full-feature router inputs), and so is LoRA (the `LoRALinear` wrapper bypasses the sharded `Linear` forward).

## Pipeline Parallelism

Run dense, untied SEQ pretraining with the same training command:

```bash
python -m scripts.tools.train --config pretrain.yaml
```

For the 24-layer 2B model on eight GPUs, set these fields in the training YAML:

```yaml
parallel:
  dp:
    mode: ddp
    size: 4
  pp:
    size: 2
    split_points: [12]
activation_checkpointing:
  mode: full
  per_stage_layers: [6, 0]
training:
  batch_per_device: 1
  grad_accum_steps: 16
```

Each pair of adjacent ranks runs one 1F1B pipeline. Layers 0 through 11 run
on its first stage, where the first six blocks recompute activations during
backward. The second stage owns the remaining blocks, final norm and language
model head. Each update uses 64 sequences across the four data replicas.
CP and TP are both one for this layout.

The stage module owns its decoder layer range and original checkpoint names.
The 1F1B schedule handles microbatch execution and same-stage DP gradient
synchronization. The executor adapts fixed-shape windows, validation and
checkpoint collection to the existing Trainer lifecycle. Training and validation
share the same token-summed loss; validation does not require a prior training step.

The normal checkpoint directory contains a complete model. Use the same
layer partition and `--resume` to restore stage optimizer states, the
learning-rate schedule and the committed data cursor. To start from weights
trained with another layout, set `training.load_state_dict.optimizer: false`.

## Gradient Accumulation

Gradient accumulation lets you simulate a larger effective batch size by accumulating gradients over multiple micro-batches before calling `optimizer.step()`.

```
Effective batch = dp_size × batch_per_device × grad_accum_steps
```

CP, TP and PP ranks share each batch, so none of these degrees scales the effective batch.
The launcher starts `dp_size × pp_size × cp_size × tp_size` processes.

Example: dp_size 4 × batch 4 × accum 8 = effective batch 256.

### How it works

Trainer divides the epoch into global data windows and chooses each learner
update's final microbatch. It calls `executor.accumulate_explicit(model, sync=...)`
with that choice; there is no executor-owned microstep counter.

Non-final microbatches suppress synchronization through `nullcontext` (`none`),
`model.no_sync()` (`ddp`), or FSDP's gradient-sync controls. The final backward
synchronizes the accumulated gradients. Trainer then clips, updates and clears
the real optimizer, and advances the scheduler once per learner update.

The objective is weighted by actual valid sample/token counts. This preserves the
global mean for uneven `flush` windows and ranks with no real samples; it is not
a fixed division by `grad_accum_steps`. `drop` skips an incomplete epoch window;
`flush` commits its remaining samples. Saved progress advances only at a complete
window boundary.

Async rollout uses `grad_accum_steps=1`: its strategy supplies weighted
microbatch losses for one complete learner update per round.

For custom executor loops, migrate `accumulate()` to
`accumulate_explicit(model, sync=...)` and call optimizer/scheduler operations
only at your chosen update boundary. `sync_gradients` remains a read-only
observation of the explicit selection. The removed accumulation wrappers no
longer suppress incorrectly placed `step()` or `zero_grad()` calls.

## Process Launching

AstrAI auto-detects the launch method:

| Detection | Strategy | Use Case |
|-----------|----------|----------|
| `torchelastic` / `torchrun` env vars | `TorchrunStrategy` | External orchestrator (`torchrun`, K8s) |
| `RANK` + `WORLD_SIZE` env vars | `TorchrunStrategy` | External launch |
| Neither | `LocalStrategy` | `python scripts/tools/train.py` (in-process spawn) |

### Local (default)

When you run `python scripts/tools/train.py --dp_size=4`, AstrAI derives the process count (`dp_size × pp_size × cp_size × tp_size`) and uses `torch.multiprocessing.start_processes` to spawn the child processes. The parent process manages signal forwarding (SIGTERM/SIGINT) and waits for all children to finish.

### Torchrun

For multi-node or SLURM environments:

```bash
torchrun --nproc_per_node=4 scripts/tools/train.py \
    --train_type=sft \
    --dp_mode=ddp \
    --dp_size=4 \
    --param_path ./params \
    --data_root_path ./dataset \
    --batch_per_device=4
```

When launched via `torchrun`, the launcher creates the worker processes. AstrAI reads `RANK`, `WORLD_SIZE`, and `LOCAL_RANK` from the environment and uses `TorchrunStrategy`; the parallelism degrees do not control process creation in this mode.

The parallelism degrees still drive scheduler `total_steps`. Set them so `dp_size × pp_size × cp_size × tp_size` equals the global `WORLD_SIZE` (including multi-node runs); a mismatched decomposition fails loudly at startup.

Raw Slurm variables such as `SLURM_PROCID`, `SLURM_NTASKS`, and `SLURM_LOCALID` are not recognized automatically. Launch through `torchrun`, or map the scheduler's variables to `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR`, and `MASTER_PORT` before starting AstrAI. The same requirement applies to launchers that expose only OpenMPI-specific variables.

## NCCL Troubleshooting

The following variables are troubleshooting options for hardware or network configurations where NCCL hangs or fails. They are not general requirements and can reduce performance by disabling peer-to-peer or GPUDirect RDMA paths:

```bash
export NCCL_P2P_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
```

Apply them only after confirming the relevant NCCL transport is the source of the failure. AstrAI does not set them in Python.

## Checkpoint Saving

All ranks participate in the executor checkpoint context and state collection;
only rank 0 publishes files. FSDP materializes sharded tensors collectively, so
non-writing ranks must remain alive until collection finishes.

The writer stages weights, training state, metrics and metadata, then publishes
the completed directory atomically. The current manifest records file sizes;
it does not compute per-file checksums. See
[checkpoint publication and resume](training.md#checkpoint) for completeness,
failure and precision contracts.

## Total Steps Calculation

The scheduler counts unpadded global windows. For an offline epoch:

```
global_batch = dp_size * batch_per_device * grad_accum_steps
full_windows, tail = divmod(remaining_samples_in_epoch, global_batch)
epoch_steps = full_windows + int(epoch_tail_policy == "flush" and tail > 0)
```

Synchronous online RL counts each window's replay passes and prompt minibatches
as separate learner updates. The shared `step_plan.py` calculations use the
resumed epoch offset and configured tail policy, keeping scheduler and progress
counts aligned with the actual update plan.

## CLI Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--dp_size` | 1 | Data-parallel replicas; the launcher starts `dp_size × pp_size × cp_size × tp_size` processes. Under `torchrun`, keep the product equal to the global `WORLD_SIZE` |
| `--dp_mode` | `fsdp` | `none`, `ddp`, or `fsdp` |
| `--cp_size` | 1 | Context-parallel group size: shards sequences across contiguous ranks (seq pretraining, requires `ddp`/`fsdp` and the torch attention backend) |
| `--tp_size` | 1 | Tensor-parallel group size: shards Linear projections over features (attention heads / ffn channels; refuses cp+tp, MoE, and LoRA) |
| `--start_method` | `spawn` | Multiprocessing start method (`spawn`, `fork`, `forkserver`) |
| `--backend` | `nccl` | Distributed backend (`nccl`, `gloo`) |
| `--master_addr` | `localhost` | Master node address |
| `--master_port` | `29500` | Master node port |
| `--device_type` | `cuda` | Device type |


Full parameter reference: [CLI Reference](params.md). Training loop and strategies: [Training Guide](training.md).
