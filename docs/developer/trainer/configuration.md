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
on pinned CPU memory between steps. For CUDA models (both plain replicated and
FSDP2/TP `DTensor` local shards), `BucketedStagingEngine` deterministically
packs parameters into byte-bounded buckets (`bucket_cap_mb=128` by default),
overlaps H2D upload, batched/fused GPU FP32 updates, and D2H writeback across
CUDA streams with double-buffered slots, and drains all completion events before
`step()` returns. Because entire buckets run in one optimizer call (while
preserving group-level step counters such as `Mano`'s alternating axis),
`AdamW(fused=True)`, `NAdamW`, `SGD`, `ShardedMuon` (`ns_batch_size`), `Mano`,
and `Nora` all work with `cpu_offload=true` and low-precision persistent storage
(`master_dtype=bfloat16` / `optimizer_state_dtype=bfloat16`) without full-model
FP32 peak memory spikes.

Optimizer checkpoints contain both the inner optimizer state and selected-format masters;
restoring copies the masters back to the compute weights. CPU and GPU placement
can change on restore. Optimizer checkpoints without masters or explicit precision metadata are rejected:
start a new run from their model weights with `load_state_dict.optimizer=False`.
Reconstructing masters from rounded BF16 weights cannot recover previous updates.

### Gradient accumulation

BF16 training with the none/DDP (`tp_size=1`) executors defaults to persistent
FP32 main gradients (`MainGradientAccumulator`). Each backward contribution is
copied or added into a parameter view of a contiguous FP32 bucket, and the
ordinary BF16 gradient is released.

Under FSDP2 (`dp.mode=fsdp`) and DTensor `replicate` (`dp.mode=ddp` with
`tp_size > 1`), `PrecisionConfig` maps directly to PyTorch's native
`MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=gradient_dtype)`:
sharded parameters remain in `master_dtype`, all-gather into `compute_dtype` for
forward/backward, and reduce-scatter in `reduce_dtype`. Intermediate
gradient-accumulation microbatches reuse native FSDP2 `no_sync`
(`set_requires_gradient_sync(False)`), accumulating locally in `compute_dtype`
and reducing in `reduce_dtype` on the synchronized microbatch.

### Distributed optimizer state

Sharding of parameters, gradients, and optimizer states is unified under
`parallel.dp.mode: fsdp` (FSDP2 over the contiguous `dp_cp` sub-mesh). The
legacy `optimizer.params.shard_state` flag has been removed and raises a clear
migration error directing users to `parallel.dp.mode='fsdp'`.

All built-in optimizers natively support 1D and 2D+ `DTensor` shards:
- `AdamW`, `NAdamW`, `SGD` update local shards directly with zero communication.
- `ShardedMuon` supports arbitrary 1D/2D+ `DeviceMesh` layouts and assigns
  matrix chunks across mesh ranks in parallel rounds so Newton-Schulz compute
  scales by `1 / mesh_world_size`.
- `Mano` and `Nora` reduce partial norms/dot-products via lightweight vector
  `all_reduce` over any sharded dimension (`Shard(0)` or `Shard(1)`) without
  gathering full matrices.

Checkpoints remain single-directory (`model.safetensors` + `optimizer.pt`), with
FSDP2/TP/PP weights and DTensor optimizer states streamed one tensor at a time
onto CPU and sliced back into local shards on load without full-GPU staging.
