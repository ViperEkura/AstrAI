# Configuration normalization

`ComponentSpec` is the runtime source of optimizer type and constructor
parameters. The CLI converts optimizer-specific flags directly to that spec.
`optimizer_name` and `optimizer_hyperparameters` remain accepted as legacy
inputs only when an explicit `optimizer` spec is absent. An explicit spec wins
over conflicting legacy metadata, preserving the optimizer that training
actually constructs.

Legacy Mano parameter names are normalized at this input boundary. Historical
fixed AdamW/NAdamW metadata constants are descriptive fields, not constructor
arguments, and are omitted from the normalized parameters.

The legacy attributes and serialized metadata are derived from the spec. They
are no longer independently writable configuration fields. To change an
optimizer, replace `config.optimizer` with a new `ComponentSpec`; stale legacy
metadata cannot override it. Existing checkpoint type-name fallback remains
in the checkpoint reader.

Async rollout device format, uniqueness, worker counts and learner separation
are checked by one pure configuration function. Runtime setup additionally
checks GPU availability and the actual learner rank/device, then produces
`ResolvedAsyncRolloutConfig` for the coordinator. Direct coordinator callers
now pass `config=ResolvedAsyncRolloutConfig(...)`, along with the model,
tokenizer path, reward model and test/runtime dependencies. Worker-specific
rank, rendezvous and tensor-layout data remain in `RolloutWorkerSpec`.

## Optimizer precision

Use one precision policy independently of optimizer placement:

```yaml
precision:
  compute_dtype: bfloat16
  gradient_dtype: float32
  master_dtype: float32
  optimizer_state_dtype: float32
  export_dtype: bfloat16
```

Compute, main gradients, persistent master weights and optimizer moments support
float32 or bfloat16. Gradient dtype model uses native parameter gradients.
Optimizer update arithmetic remains FP32; selecting BF16 master or moment
storage rounds those values after every step and can lose small updates.
Optimizer step counters remain FP32. Dense FP32-only models use the same
precision optimizer protocol and reuse their compute parameters as masters;
the underlying optimizer still performs the native FP32 update.

Library defaults preserve the model factory's compute dtype and native export
dtype (None); the CLI defaults compute to bfloat16. Other defaults are float32.
CLI flags such as --master_dtype and --export_dtype override individual YAML
precision fields. Old FP32 class aliases and model_dtype/executor gradient
configuration bridges have been removed.

The optimizer exposes named master views through master_state_dict; the executor
prepares export and training snapshots in checkpoint_context. Parameter-object
matching preserves tied names without inspecting storage addresses. The
checkpoint callback consumes those snapshots and owns persistence only.

An explicit export_dtype controls model.safetensors only. Float32 exports use
actual master weights when present. Checkpoints also save original compute
weights in training_model.pt, alongside masters and moments in their actual
storage formats. Full resume loads the original compute weights and requires
matching compute, gradient, master and state precision; export precision may
change. A warm start reads the exported model weights.

Set `optimizer.params.cpu_offload: true` to store masters and optimizer state
on pinned CPU memory between steps. For a CUDA model, parameters and moments
are staged in deterministic byte-bounded buckets (default 128 MB) onto GPU for
batched/fused FP32 updates across overlapping upload, compute, and download
CUDA streams, then written back to pinned host memory while refreshing GPU
weights. The same deterministic bucketing is used for resident BF16 master or
moment storage so updates never trigger full-model FP32 memory spikes. All
streams and completion events are drained before `step()` returns.

When `master_dtype` and `optimizer_state_dtype` are both `float32`,
`cpu_offload` is `false`, and the model already stores FP32 parameters without
`main_grad` (including the default FSDP2 / `replicate` path), training runs the
native optimizer directly with zero wrapper overhead.

### FSDP2 / DTensor mixed precision and sharded state

Under `parallel.dp.mode: fsdp` (and `ddp` with `tp.size > 1`, which uses
PyTorch native `replicate`), `PrecisionConfig` maps directly to
`MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=gradient_dtype)`.
Parameters remain sharded in `master_dtype`, are cast to `compute_dtype` on
all-gather, and reduce gradients in `gradient_dtype`. Checkpoint saving and
resuming stream-gather and slice DTensor weights and optimizer states per
tensor onto CPU without materializing the full model on GPU.

### Gradient accumulation

BF16 training with the none/DDP (`tp=1`) executors defaults to persistent FP32
main gradients (`MainGradientAccumulator`). Set `precision.gradient_dtype` to
`model` for native autograd/DDP accumulation, or `bfloat16` for explicit BF16
gradient storage. Under FSDP2 / `replicate`, `gradient_dtype` directly controls
`MixedPrecisionPolicy.reduce_dtype`.
