# CLI Parameter Reference

This reference covers common options and their interactions. Run each script
with `--help` for the complete current option list.

## Contents

- [Training Parameters](#training-parameters)
- [Inference Server](#inference-server-serverpy)
- [Generate](#generate-generatepy)
- [Preprocess](#preprocess-preprocesspy)

## Training Parameters

### Basic Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--config`, `-c` | YAML config file; explicit CLI options override YAML values | None |
| `--train_type` | Training type (`seq`, `sft`, `dpo`, `grpo`, `online_grpo`, `online_dpo`, `online_ppo`) | required |
| `--data_root_path` | Dataset root directory | required |
| `--param_path` | Model parameters or checkpoint path | required |
| `--resume` | Restore the data cursor and training extras; component flags can override state loading | False |
| `--load_state_dict` | JSON mapping of model/optimizer/scheduler loading flags | Model + optimizer; all three on resume |
| `--n_epoch` | Total training epochs | 1 |
| `--batch_per_device` | Batch size per device | 1 |
| `--grad_accum_steps` | Gradient accumulation steps between optimizer steps | 1 |
| `--epoch_tail_policy` | How to handle an incomplete optimizer window at epoch end (`drop`, `flush`) | `drop` |
| `--loss_backend` | Cross-entropy backend for `seq`/`sft` (`torch` or `cuda_linear_ce`) | `torch` |
| `--loss_chunk_size` | Token chunk size for `cuda_linear_ce` | 512 |

### Learning Rate Scheduling

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--warmup_ratio` | Fraction of total steps used for LR warmup | 0.05 |
| `--max_lr` | Maximum learning rate (cosine decay after warmup) | 3e-4 |
| `--max_grad_norm` | Maximum gradient norm for clipping; `TrainConfig` validates it as positive (or `None`) | 1.0 |

### Optimizer

The default `muon_adamw` optimizer sends matrix parameters through **Muon** and
non-matrix parameters through **AdamW** (`fused=True`).

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--optimizer` | Built-in optimizer (`muon_adamw`, `nora_nadamw`, `mano_adamw`) | `muon_adamw` |
| `--weight_decay` | Weight decay for optimizer parameter groups that are eligible for decay | 0.1 |
| `--muon_momentum` | Muon momentum factor | 0.95 |
| `--muon_nesterov`, `--no-muon_nesterov` | Enable or disable Nesterov momentum for Muon | enabled |
| `--muon_ns_steps` | Newton-Schulz iteration steps for Muon | 5 |
| `--muon_reuse_ns_buffers`, `--no-muon_reuse_ns_buffers` | Reuse Newton-Schulz scratch buffers within each matrix update | disabled |
| `--muon_ns_kernels`, `--no-muon_ns_kernels` | Use optional symmetric CUDA kernels for eligible Muon NS matrices | disabled |
| `--muon_ns_batch_size` | Maximum same-shape matrices per optional Muon NS batch | 4 |
| `--muon_adjust_lr` | Muon LR adjustment strategy (`original`, `match_rms_adamw`) | `match_rms_adamw` |

`nora_nadamw` routes internal `Linear.weight` matrices to **Nora** and
embeddings, the LM head, norms, biases, LoRA factors, and fallback parameters to
**NAdamW**. Parameters are classified by module role and identity, so tied
embedding/head weights occur in exactly one group. Nora requires complete rows
under DTensor sharding and rejects layouts sharded along the last dimension.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--nora_lr` | Nora learning rate | 5e-3 |
| `--nora_beta` | Nora momentum-buffer EMA factor | 0.95 |
| `--nora_momentum` | Nora Nesterov interpolation factor | 0.95 |
| `--nora_weight_decay` | Nora matrix weight decay | 0.0 |

`mano_adamw` routes internal `Linear.weight` matrices to **Mano** (manifold
normalized optimizer) and the remaining parameters to **AdamW**. Mano projects
the momentum onto the tangent space of the Oblique manifold and normalizes it,
alternating the projection axis (row/column) each step — replacing Muon's
Newton-Schulz iteration with a cheaper normalization.

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--mano_momentum` | Mano momentum factor | 0.95 |
| `--mano_nesterov`, `--no-mano_nesterov` | Enable or disable Mano Nesterov momentum | enabled |

Optimizer identity and hyperparameters are saved in checkpoint metadata. Optimizer
states are intentionally not interchangeable: resume older MuonAdamW checkpoints
with `--optimizer=muon_adamw`.

### Data Loading

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--window_size` | Max input sequence length | model config `max_position_embeddings` |
| `--stride` | Stride for sliding window over sequences | None |
| `--random_seed` | Random seed for reproducibility | 3407 |
| `--num_workers` | DataLoader worker processes | 4 |
| `--pin_memory`, `--no-pin_memory` | Enable or disable DataLoader pinned memory | enabled |

### Checkpoint & Resume

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--ckpt_interval` | Optimizer steps between checkpoints | 5000 |
| `--ckpt_dir` | Checkpoint save directory | checkpoint |
| `--start_epoch` | Resume from epoch (0 = from scratch) | 0 |
| `--start_samples` | Resume from sample count per rank | 0 |

### Validation

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--val_split` | Ratio to split from training dataset for validation (e.g. 0.05) | None |
| `--val_step` | Number of optimizer steps between validation runs | 1000 |

### Logging

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--metrics` | Repeatable metric option (for example, `--metrics loss --metrics lr --metrics val_loss`) | `loss`, `lr`, `grad_norm` |

`grad_snr` is opt-in. To enable it, include `--metrics grad_snr` alongside the other desired metrics. It tracks the temporal EMA of at most 65,536 fixed, stratified gradient coordinates
per rank after global objective normalization, DDP reduction and clipping.
First moments use FP32; sampled squared norms accumulate in FP64. State and sampling
cadence survive a full resume and advance only with committed optimizer updates.
The first observation, non-finite observations, zero signal and unresolved variance
omit the value rather than report a misleading finite SNR. Unsampled steps also omit it.

This is a sampled stability diagnostic along changing model weights, not a fixed-weight
Gradient Noise Scale or a guaranteed optimal batch size. Coordinate sampling and token
correlations limit interpretation. It supports eager offline SEQ/SFT/DPO with none/DDP;
CP/TP/FSDP, online training and compiled training are rejected when enabled.
Old checkpoints without estimator state require a warm start to enable the diagnostic;
changing its sampling interval during a full resume is rejected.

### Gradient Checkpointing

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--gradient_checkpointing`, `--no-gradient_checkpointing` | Enable or disable activation checkpointing for MLP modules | disabled |

### Miscellaneous

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--compile` | Enable `torch.compile` with mode `default`, `reduce-overhead`, or `max-autotune`; omit to disable | None |
| `--dry-run` | Validate the merged configuration and print the training plan without training | False |

### Distributed Training

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--dp_size` | Data-parallel replicas; total processes = `dp_size × pp_size × cp_size × tp_size` | 1 |
| `--cp_size` | Context parallelism: shard sequences across contiguous ranks (`seq` pretraining) | 1 |
| `--tp_size` | Tensor-parallel group size: shards Linear projections over features (attention heads / ffn channels) | 1 |
| `--pp_size` | Pipeline stages per data replica (`seq` pretraining with `none`/`ddp`/`fsdp`) | 1 |
| `--pp_split_points` | First decoder layer of each subsequent pipeline stage (repeatable; maps to `parallel.pp.split_points`) | () |
| `--pp_checkpoint_counts` | Leading decoder blocks to recompute per pipeline stage (repeatable; maps to `activation_checkpointing.per_stage_layers`) | () |
| `--dp_mode` | Parallel strategy (`none`, `ddp`, `fsdp`) | fsdp |
| `--device_type` | Device type | cuda |
| `--start_method` | Multiprocessing start method (`spawn`, `fork`, `forkserver`) | spawn |
| `--backend` | Distributed training backend | nccl |
| `--process_group_timeout` | Seconds a stalled collective may block before aborting | None |
| `--master_addr` | Master node address | localhost |
| `--master_port` | Master node port | 29500 |

### Strategy-specific

| Parameter | Description | Default | Used by |
|-----------|-------------|---------|---------|
| `--dpo_beta` | DPO beta value | 0.1 | `dpo`, `online_dpo` |
| `--label_smoothing` | Label smoothing for cross-entropy loss | 0.0 | `seq`, `sft` |
| `--group_size` | GRPO/rollout group size | 4 | `grpo`, `online_grpo`, `online_dpo`, `online_ppo` |
| `--grpo_clip_eps` | Clipping epsilon for the PPO-style surrogate loss | 0.2 | `grpo`, `online_grpo`, `online_ppo` |
| `--grpo_kl_coef` | KL penalty coefficient | 0.01 | `grpo`, `online_grpo`, `online_ppo` |
| `--ppo_gamma` | PPO reward discount factor | 1.0 | `online_ppo` |
| `--ppo_gae_lambda` | PPO GAE bias/variance trade-off | 0.95 | `online_ppo` |
| `--ppo_vf_coef` | PPO value-loss coefficient | 0.5 | `online_ppo` |
| `--grpo_clip_eps_low` | Optional lower clip epsilon; defaults to `grpo_clip_eps` | None | `grpo`, `online_grpo` |
| `--grpo_clip_eps_high` | Optional upper clip epsilon for DAPO Clip-Higher | None | `grpo`, `online_grpo` |
| `--grpo_loss_aggregation` | Loss weighting: DAPO-style `token` or equal-weight `sequence` | token | `grpo`, `online_grpo` |
| `--grpo_overlong_max_len` | Optional maximum response length for DAPO soft overlong shaping | None | `grpo`, `online_grpo` |
| `--grpo_overlong_buffer_len` | Linear penalty window before `grpo_overlong_max_len` | 0 | `grpo`, `online_grpo` |
| `--grpo_overlong_penalty_scale` | Scale for the soft overlong reward penalty | 1.0 | `grpo`, `online_grpo` |
| `--moe_aux_loss_coef` | MoE load-balancing auxiliary loss coefficient (`0` disables) | 0.01 | MoE models |
| `--neftune_alpha` | NEFTune noise alpha (0=disabled, typical: 5.0) | 0.0 | `sft` |

### Online Rollout

`online_grpo` and `online_dpo` are factory aliases for the existing `grpo` and
`dpo` strategy classes; online behavior is enabled by rollout components rather
than separate strategy subclasses. `online_ppo` is a dedicated actor-critic
strategy: a `ValueModel` critic supplies GAE advantages, and its state persists
as `value_model.pt`/`value_optimizer.pt` checkpoint extras (required for
resume). All online strategies work directly with prompt JSONL files via the
registered `PromptDataset` and require a reward factory or score function via
`--reward_model module:qualified_name` or `--reward_model /path/to/verifier.py:compute_score`
(or `training.reward_model` in YAML; Python callers use `TrainConfig.reward_model_fn`).
See the [rollout example](training.md#configuring-asynchronous-rollout-from-the-cli).

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--reward_model` | Reward factory or score function (`module:name` or `path.py:name`) | None |
| `--rollout_mode` | Rollout execution mode (`sync` colocated/DDP or `async_round` single-node workers) | `sync` |
| `--rollout_devices` | Indexed logical CUDA devices for `async_round` workers (repeatable) | () |
| `--rollout_max_policy_lag` | Maximum accepted rollout/live policy-version gap (`async_round` uses `1`) | None |
| `--rollout_temperature` | Rollout sampling temperature | 0.7 |
| `--rollout_top_k` | Rollout top-k filtering (`0` disables) | 0 |
| `--rollout_top_p` | Rollout nucleus sampling threshold | 0.9 |
| `--rollout_max_tokens` | Maximum generated tokens per response | 1024 |
| `--rollout_enable_thinking` | Default `enable_thinking` flag passed to `apply_chat_template` | None |
| `--rollout_thinking_budget` | Optional token budget cap for `<think>` blocks | None |
| `--rollout_ensure_token_closure`, `--no-rollout_ensure_token_closure` | Force closing open structured tags (e.g. `</think>`) before cutoff | disabled |
| `--rollout_val_temperature` | Validation rollout temperature (`0` = greedy); unset inherits `rollout_temperature` | None |
| `--rollout_val_top_p` | Validation top-p; unset inherits `rollout_top_p` | None |
| `--rollout_val_top_k` | Validation top-k; unset inherits `rollout_top_k` | None |
| `--rollout_val_max_tokens` | Validation max tokens; unset inherits `rollout_max_tokens` | None |
| `--rollout_val_group_size` | Validation responses per prompt; unset inherits the strategy's group size | None |
| `--rollout_val_thinking_budget` | Validation thinking token budget; unset inherits training | None |
| `--rollout_val_enable_thinking` | Validation `enable_thinking` flag; unset inherits training | None |
| `--rollout_pool_seq_len` | Sequence budget per rollout request when sizing the KV pool (longest prompt + `rollout_max_tokens`); unset uses `max_position_embeddings` | None |
| `--rl_update_epochs` | Learner update epochs per collected rollout round | 1 |
| `--rl_minibatch_prompts` | Prompts per independent learner update within a round | None |
| `--gradient_chunked_logprobs`, `--no-gradient_chunked_logprobs` | Recompute training log-probabilities in chunks to reduce memory | disabled |
| `--async_train_microbatch_prompts` | Prompts per backward pass in an `async_round` learner update | 1 |
| `--rollout_startup_timeout_s` | Async worker startup timeout (seconds) | 300.0 |
| `--rollout_worker_timeout_s` | Async generation timeout per round (seconds) | 600.0 |
| `--rollout_weight_timeout_s` | Async NCCL weight broadcast and ACK timeout (seconds) | 600.0 |

### Scheduler

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--schedule_type` | LR scheduler type (`cosine`, `sgdr`, `wsd`) | cosine |
| `--min_rate` | Minimum LR as fraction of base LR (`cosine`/`sgdr`/`wsd` interpolate smoothly from `1.0` to `min_rate`) | 0.01 |
| `--cycle_length` | SGDR first cycle length in steps | None (total_steps - warmup_steps) |
| `--t_mult` | SGDR cycle length multiplier per restart | 2 |
| `--stable_steps` | WSD stable plateau steps | None (80% of post-warmup steps) |
| `--decay_steps` | WSD decay steps | None (total_steps - warmup_steps - stable_steps) |

### Precision

| Parameter | CLI default | Description |
| --- | --- | --- |
| `--compute_dtype` | `bfloat16` | Forward/backward computation dtype (`bfloat16`, `float32`) |
| `--master_dtype` | `float32` | Master weight, gradient reduction, and optimizer state dtype (`float32`, `bfloat16`) |
| `--export_dtype` | native compute dtype | Exported `model.safetensors` dtype (`bfloat16`, `float32`, `float16`) |
| `--dp_cpu_offload` | `false` | Offload DDP/FSDP parameters, gradients, and optimizer states to pinned CPU memory |

These override fields in the top-level YAML `precision` and `parallel.dp` sections.
For layout details and CPU offload behavior, see
[precision configuration](../developer/trainer/configuration.md#optimizer-precision).
For launch examples, see [training](training.md) and [distributed training](distributed.md).

## Inference Server (`server.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--config`, `-c` | path | `None` | Serving YAML config. CLI flags override YAML values |
| `--host` | str | `127.0.0.1` | Host address |
| `--port` | int | `8000` | Port number |
| `--param_path` | path | `project_root/params` | Path to model parameters |
| `--device` | str | `cuda` | Device to load model on |
| `--dtype` | str | `bfloat16` | Model weights dtype (`bfloat16`, `float16`, `float32`) |
| `--max_batch_size` | int | `16` | Maximum batch size for continuous batching |
| `--max_seq_len` | int | model config `max_position_embeddings` | Maximum sequence length (KV cache size + prompt truncation) |
| `--reload` | flag | `False` | Enable auto-reload for development |

Usage:
```bash
python scripts/tools/server.py --param_path ./params --device cuda --dtype bfloat16
```

YAML config (a `server:` section; explicit CLI flags override YAML values):
```bash
python scripts/tools/server.py --config serve.yaml
```
```yaml
server:
  host: 127.0.0.1
  port: 8000
  device: cuda
  dtype: bfloat16
  max_batch_size: 16
  max_seq_len: null
```
`serve.yaml` also carries a `runtime:` section for the Docker wrapper; see
[Docker Serving](../developer/docker/serving.md).

See [Inference Guide](inference.md) for HTTP API documentation.

## Generate (`generate.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--param_path` | str | required | Path to the model directory |
| `--input_json_file` | str | required | Path to the input JSONL file |
| `--output_json_file` | str | required | Path to the output JSONL file |
| `--question_key` | str | `question` | Key for the question in input JSON |
| `--response_key` | str | `response` | Key for the response in output JSON |
| `--temperature` | float | `0.8` | Sampling temperature |
| `--top_k` | int | `50` | Top-k filtering |
| `--top_p` | float | `0.95` | Nucleus sampling threshold |
| `--batch_size` | int | `1` | Batch size for generation |
| `--num_samples` | int | `1` | Responses per prompt |
| `--max_seq_len` | int | `2048` | KV cache sequence length |
| `--frequency_penalty` | float | `0.0` | Frequency penalty |
| `--rep_window` | int | `64` | Recent prompt tokens included in the frequency penalty; all generated tokens are also counted |

Usage:
```bash
python scripts/tools/generate.py \
    --param_path ./params \
    --input_json_file input.jsonl \
    --output_json_file output.jsonl
```

## Preprocess (`preprocess.py`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `input_files` | path(s) | required | One or more existing `.jsonl` or `.json` paths. Wildcards work only when expanded by the invoking shell; the CLI does not expand globs itself. |
| `--output_dir`, `-o` | path | required | Output directory for processed data |
| `--config`, `-c` | path | required | Preprocessing pipeline config (JSON) |
| `--tokenizer_path` | str | `params` | Path to tokenizer directory |
| `--batch_size` | int | config value (`256` by default) | Override records processed per batch; must be at least 1 |

Usage:
```bash
python scripts/tools/preprocess.py data/part-000.jsonl data/part-001.jsonl -o output/ -c sft.json
```

See [Preprocessing Guide](preprocessing.md) for config file format and examples.

---
