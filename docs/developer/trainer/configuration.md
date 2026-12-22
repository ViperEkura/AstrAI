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

Precision is configured through two training dtypes plus an optional export dtype:

```yaml
precision:
  compute_dtype: bfloat16
  master_dtype: float32
  export_dtype: bfloat16
```

- `compute_dtype` (`bfloat16` | `float32` | `None`): forward/backward compute dtype.
  Library defaults preserve the model factory's dtype (`None`); the CLI defaults to `bfloat16`.
- `master_dtype` (`float32` | `bfloat16`, default `float32`): storage dtype for master weights,
  accumulated/reduced gradients, and optimizer states. Inverted `compute_dtype=float32` with
  `master_dtype=bfloat16` is rejected.
- `export_dtype` (`bfloat16` | `float32` | `float16` | `None`): controls `model.safetensors` only.
  Checkpoints also save the original training weights in `training_model.pt`. Full resume requires
  matching `compute_dtype` and `master_dtype`; `export_dtype` may change freely.

CLI flags `--compute_dtype`, `--master_dtype`, and `--export_dtype` override individual YAML fields.

### Distributed FSDP2 / `replicate` mixed precision and CPU offload

Under `parallel.dp.mode: fsdp` (`fully_shard`) and `parallel.dp.mode: ddp` (PyTorch FSDP2
`replicate`), weights, gradients, and optimizer states stay in `master_dtype` and training runs
the native optimizer directly with zero wrapper overhead. When `compute_dtype != master_dtype`,
`PrecisionConfig` maps directly to
`MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=master_dtype, cast_forward_inputs=False)`.

Set `parallel.dp.cpu_offload: true` (CLI `--dp_cpu_offload`) with `dp.mode: ddp` or `fsdp` to
enable PyTorch native `CPUOffloadPolicy(pin_memory=True)`, keeping parameters, gradients, and
optimizer states in pinned CPU memory while streaming layers to GPU for forward/backward.
Checkpoint saving and resuming stream-gather and slice DTensor weights and optimizer states per
tensor onto CPU without materializing the full model on GPU.

### Single-device (`dp.mode: none`)

When `compute_dtype == master_dtype`, single-device runs use the native optimizer directly.
When `compute_dtype: bfloat16` and `master_dtype: float32`, `NoneExecutor` attaches a local
FP32 `MainGradientAccumulator` and `PrecisionOptimizer` maintains FP32 master weights on the
same device while keeping the model weights in BF16 for single-process training and online RL
in-process inference.
