import json
import os
from collections.abc import Callable
from dataclasses import asdict, fields
from functools import partial

import click
import torch
from click.core import ParameterSource

from astrai.config import (
    ActivationCheckpointingConfig,
    CheckpointConfig,
    ComponentSpec,
    CPConfig,
    DataLoaderConfig,
    DPConfig,
    LauncherConfig,
    ModelConfig,
    ParallelConfig,
    PPConfig,
    PrecisionConfig,
    RolloutConfig,
    TPConfig,
    TrainConfig,
)
from astrai.config.cli import (
    DEFAULT_YAML_SECTIONS,
    GroupedCommand,
    OptSpec,
    apply_specs,
    load_yaml_config,
    merge_yaml_into_kwargs,
)
from astrai.config.train_config import (
    BACKENDS,
    DP_MODES,
    ROLLOUT_MODES,
    START_METHODS,
)
from astrai.logging import setup_logging
from astrai.model import ValueModel
from astrai.optimization.optimizer import OptimizerFactory
from astrai.trainer import Trainer, TrainRuntimeDependencies
from astrai.trainer.rollout.reward import build_reward_factory
from astrai.trainer.strategy import StrategyFactory

_TRAIN_TYPE = StrategyFactory.list_registered()
_DP = sorted(DP_MODES)
_SCHEDULES = ["cosine", "sgdr", "wsd"]
_OPTIMIZERS = OptimizerFactory.list_registered()
_BACKENDS = sorted(BACKENDS)
_START_METHODS = sorted(START_METHODS)

# Option table: types/defaults marked AUTO are inferred from TrainConfig
# fields; everything else (CLI-only options and default overrides) is
# declared inline. Table order is the --help order.
_SPECS = [
    OptSpec(
        "config_path",
        "Paths & Setup",
        type=click.Path(exists=True),
        param_decls=("--config", "-c", "config_path"),
        help="YAML config file. CLI flags override YAML values.",
    ),
    OptSpec("train_type", "Paths & Setup", choices=_TRAIN_TYPE, help="Training type."),
    OptSpec(
        "data_root_path",
        "Paths & Setup",
        type=click.Path(exists=True),
        help="Root directory of the dataset.",
    ),
    OptSpec(
        "param_path",
        "Paths & Setup",
        type=click.Path(exists=True),
        help="Path to model parameters or resume checkpoint.",
    ),
    OptSpec(
        "resume",
        "Paths & Setup",
        is_flag=True,
        default=False,
        help="Resume from checkpoint.",
    ),
    OptSpec(
        "load_state_dict",
        "Training",
        type=str,
        default=None,
        help='Component loading flags as JSON, e.g. {"optimizer": false, "scheduler": false}.',
    ),
    OptSpec("n_epoch", "Training", help="Number of epochs."),
    OptSpec("batch_per_device", "Training", default=1, help="Batch size per GPU."),
    OptSpec(
        "grad_accum_steps",
        "Training",
        help="Gradient accumulation steps.",
    ),
    OptSpec(
        "epoch_tail_policy",
        "Training",
        choices=["drop", "flush"],
        help="How to handle an incomplete optimizer window at epoch end.",
    ),
    OptSpec("max_grad_norm", "Training", help="Max gradient norm for clipping."),
    OptSpec(
        "warmup_ratio",
        "LR Schedule",
        type=float,
        default=0.05,
        help="Fraction of total steps for LR warmup.",
    ),
    OptSpec(
        "max_lr",
        "Optimizer",
        type=float,
        default=3e-4,
        help="Max learning rate.",
    ),
    OptSpec(
        "optimizer",
        "Optimizer",
        choices=_OPTIMIZERS,
        default="muon_adamw",
        help="Built-in optimizer.",
    ),
    OptSpec(
        "weight_decay",
        "Optimizer",
        type=float,
        default=0.1,
        help="Weight decay for eligible optimizer parameters.",
    ),
    OptSpec(
        "nora_lr", "Optimizer", type=float, default=5e-3, help="Nora learning rate."
    ),
    OptSpec(
        "nora_beta", "Optimizer", type=float, default=0.95, help="Nora EMA factor."
    ),
    OptSpec(
        "nora_momentum",
        "Optimizer",
        type=float,
        default=0.95,
        help="Nora update momentum.",
    ),
    OptSpec(
        "nora_weight_decay",
        "Optimizer",
        type=float,
        default=0.0,
        help="Nora weight decay.",
    ),
    OptSpec(
        "muon_momentum",
        "Optimizer",
        type=float,
        default=0.95,
        help="Muon momentum factor.",
    ),
    OptSpec(
        "muon_nesterov",
        "Optimizer",
        type=bool,
        default=True,
        help="Muon Nesterov.",
    ),
    OptSpec(
        "muon_ns_steps",
        "Optimizer",
        type=int,
        default=5,
        help="Muon Newton-Schulz steps.",
    ),
    OptSpec(
        "muon_reuse_ns_buffers",
        "Optimizer",
        type=bool,
        default=False,
        help="Reuse Muon NS scratch buffers within each matrix update.",
    ),
    OptSpec(
        "muon_ns_kernels",
        "Optimizer",
        type=bool,
        default=False,
        help="Use optional symmetric kernels for eligible Muon NS matrices.",
    ),
    OptSpec(
        "muon_ns_batch_size",
        "Optimizer",
        type=int,
        default=4,
        help="Maximum same-shape matrices per optional Muon NS batch.",
    ),
    OptSpec(
        "muon_adjust_lr",
        "Optimizer",
        choices=["original", "match_rms_adamw"],
        default="match_rms_adamw",
        help="Muon LR adjustment strategy.",
    ),
    OptSpec(
        "mano_momentum",
        "Optimizer",
        type=float,
        default=0.95,
        help="Mano momentum factor.",
    ),
    OptSpec(
        "mano_nesterov",
        "Optimizer",
        type=bool,
        default=True,
        help="Mano Nesterov momentum.",
    ),
    OptSpec("random_seed", "Data Loading", help="Random seed."),
    OptSpec("num_workers", "Data Loading", default=4, help="DataLoader workers."),
    OptSpec("pin_memory", "Data Loading", default=True, help="Pin memory."),
    OptSpec(
        "window_size",
        "Data Loading",
        type=int,
        default=None,
        help="Max input sequence length.",
    ),
    OptSpec(
        "stride",
        "Data Loading",
        type=int,
        default=None,
        help="Step size for sliding window.",
    ),
    OptSpec(
        "label_smoothing",
        "Data Loading",
        type=float,
        default=0.0,
        help="Label smoothing.",
    ),
    OptSpec(
        "loss_backend",
        "Training",
        choices=["torch", "cuda_linear_ce"],
        default="torch",
        help="Loss head implementation for seq/SFT/DFT/ASFT training.",
    ),
    OptSpec(
        "loss_chunk_size",
        "Training",
        type=int,
        default=512,
        help="Token chunk size for memory-bounded linear CE/DFT/ASFT loss.",
    ),
    OptSpec(
        "asft_kl_coef",
        "Algorithm",
        type=float,
        default=0.05,
        help="KL anchoring coefficient (lambda) for ASFT.",
    ),
    OptSpec(
        "asft_kl_type",
        "Algorithm",
        choices=["forward", "reverse"],
        default="forward",
        help="KL divergence direction for ASFT: forward KL(ref||policy) or reverse KL(policy||ref).",
    ),
    OptSpec("dpo_beta", "Algorithm", type=float, default=0.1, help="DPO beta."),
    OptSpec(
        "dpo_nll_weight",
        "Algorithm",
        type=float,
        default=0.0,
        help="Auxiliary NLL (SFT) loss weight on chosen responses for DPO (RPO).",
    ),
    OptSpec("group_size", "Algorithm", type=int, default=4, help="GRPO group size."),
    OptSpec(
        "grpo_clip_eps",
        "Algorithm",
        type=float,
        default=0.2,
        help="GRPO clip epsilon.",
    ),
    OptSpec(
        "grpo_clip_eps_low",
        "Algorithm",
        type=float,
        default=None,
        help="Optional lower GRPO clip epsilon; defaults to --grpo_clip_eps.",
    ),
    OptSpec(
        "grpo_clip_eps_high",
        "Algorithm",
        type=float,
        default=None,
        help="Optional upper GRPO clip epsilon for DAPO Clip-Higher.",
    ),
    OptSpec(
        "grpo_loss_aggregation",
        "Algorithm",
        choices=["token", "sequence"],
        default="token",
        help="Aggregate GRPO loss by token (DAPO) or equally by sequence.",
    ),
    OptSpec(
        "grpo_overlong_max_len",
        "Algorithm",
        type=int,
        default=None,
        help="Optional response length limit for DAPO soft overlong shaping.",
    ),
    OptSpec(
        "grpo_overlong_buffer_len",
        "Algorithm",
        type=int,
        default=0,
        help="Length of the linear DAPO overlong penalty window.",
    ),
    OptSpec(
        "grpo_overlong_penalty_scale",
        "Algorithm",
        type=float,
        default=1.0,
        help="Scale applied to the DAPO soft overlong penalty.",
    ),
    OptSpec(
        "grpo_kl_coef",
        "Algorithm",
        type=float,
        default=0.01,
        help="GRPO KL penalty coefficient.",
    ),
    OptSpec(
        "ppo_gamma",
        "Algorithm",
        type=float,
        default=1.0,
        help="PPO reward discount factor.",
    ),
    OptSpec(
        "ppo_gae_lambda",
        "Algorithm",
        type=float,
        default=0.95,
        help="PPO GAE bias/variance trade-off.",
    ),
    OptSpec(
        "ppo_vf_coef",
        "Algorithm",
        type=float,
        default=0.5,
        help="PPO value-loss coefficient.",
    ),
    OptSpec(
        "moe_aux_loss_coef",
        "Algorithm",
        help="MoE load balancing auxiliary loss coefficient (0=disable).",
    ),
    OptSpec(
        "rollout_mode",
        "Algorithm",
        choices=sorted(ROLLOUT_MODES),
        help="Synchronous or asynchronous rollout.",
    ),
    OptSpec(
        "rollout_devices",
        "Algorithm",
        help="Indexed logical CUDA devices; repeat once per async worker.",
    ),
    OptSpec(
        "rollout_worker_timeout_s",
        "Algorithm",
        help="Generation timeout per async round.",
    ),
    OptSpec(
        "rollout_startup_timeout_s", "Algorithm", help="Async worker startup timeout."
    ),
    OptSpec(
        "rollout_weight_timeout_s",
        "Algorithm",
        help="NCCL weight synchronization timeout.",
    ),
    OptSpec(
        "async_train_microbatch_prompts",
        "Algorithm",
        help="Prompts per backward pass in an async update.",
    ),
    OptSpec(
        "reward_model",
        "Algorithm",
        type=str,
        default=None,
        help="Reward factory as module:qualified_name.",
    ),
    OptSpec(
        "rl_update_epochs", "Algorithm", help="Learner epochs per collected round."
    ),
    OptSpec(
        "rl_minibatch_prompts",
        "Algorithm",
        help="Prompts per independent learner update.",
    ),
    OptSpec(
        "gradient_chunked_logprobs",
        "Algorithm",
        help="Recompute training logprobs in chunks.",
    ),
    OptSpec(
        "rollout_max_policy_lag",
        "Algorithm",
        help="Maximum accepted rollout/live policy-version gap.",
    ),
    OptSpec("rollout_temperature", "Algorithm", help="Rollout temperature."),
    OptSpec("rollout_top_k", "Algorithm", help="Rollout top-k (0=disable)."),
    OptSpec("rollout_top_p", "Algorithm", help="Rollout top-p."),
    OptSpec("rollout_max_tokens", "Algorithm", help="Max tokens per rollout response."),
    OptSpec(
        "rollout_ensure_token_closure",
        "Algorithm",
        help="Force closing open structured tags (e.g. </think>) before rollout cutoff.",
    ),
    OptSpec(
        "rollout_thinking_budget",
        "Algorithm",
        help="Optional token budget cap for <think> blocks during rollout.",
    ),
    OptSpec(
        "rollout_enable_thinking",
        "Algorithm",
        help="Default enable_thinking flag passed to apply_chat_template during rollout.",
    ),
    OptSpec(
        "rollout_val_temperature",
        "Algorithm",
        help="Validation rollout temperature (0=greedy; unset inherits training).",
    ),
    OptSpec(
        "rollout_val_top_p",
        "Algorithm",
        help="Validation rollout top-p (unset inherits training).",
    ),
    OptSpec(
        "rollout_val_top_k",
        "Algorithm",
        help="Validation rollout top-k (unset inherits training).",
    ),
    OptSpec(
        "rollout_val_max_tokens",
        "Algorithm",
        help="Validation rollout max tokens (unset inherits training).",
    ),
    OptSpec(
        "rollout_val_group_size",
        "Algorithm",
        help="Validation responses per prompt (unset inherits training group).",
    ),
    OptSpec(
        "rollout_val_thinking_budget",
        "Algorithm",
        help="Validation thinking token budget (unset inherits training).",
    ),
    OptSpec(
        "rollout_val_enable_thinking",
        "Algorithm",
        help="Validation enable_thinking flag (unset inherits training).",
    ),
    OptSpec(
        "rollout_pool_seq_len",
        "Algorithm",
        help="KV pool seq budget per rollout request (unset: model context window).",
    ),
    OptSpec("neftune_alpha", "Algorithm", help="NEFTune noise alpha."),
    OptSpec("val_split", "Validation", help="Validation split ratio."),
    OptSpec("val_step", "Validation", help="Steps between validation runs."),
    OptSpec(
        "metrics",
        "Validation",
        help="Metrics to log (repeatable). grad_snr is an opt-in sampled temporal diagnostic.",
    ),
    OptSpec("ckpt_interval", "Checkpoint", help="Steps between checkpoints."),
    OptSpec(
        "ckpt_dir",
        "Checkpoint",
        type=click.Path(),
        default="checkpoint",
        help="Checkpoint directory.",
    ),
    OptSpec("start_epoch", "Checkpoint", help="Start epoch."),
    OptSpec("start_samples", "Checkpoint", help="Start samples (per rank)."),
    OptSpec(
        "save_reference_model",
        "Checkpoint",
        help="Save strategy reference model weights in checkpoints.",
    ),
    OptSpec(
        "allow_reference_reanchor",
        "Checkpoint",
        help="Allow re-anchoring reference model when resuming without saved reference weights.",
    ),
    OptSpec(
        "dp_size",
        "Distributed",
        help="Data-parallel replicas; total processes = dp_size x cp_size x tp_size x pp_size.",
    ),
    OptSpec("pp_size", "Distributed", help="Pipeline stages per data replica."),
    OptSpec(
        "pp_split_points",
        "Distributed",
        type=int,
        multiple=True,
        help="First decoder layer of each subsequent stage.",
    ),
    OptSpec(
        "pp_checkpoint_counts",
        "Distributed",
        type=int,
        multiple=True,
        help="Number of leading blocks to recompute per stage.",
    ),
    OptSpec(
        "cp_size",
        "Distributed",
        type=int,
        default=None,
        help="Context parallelism: shard sequences across contiguous ranks (seq pretraining).",
    ),
    OptSpec(
        "tp_size",
        "Distributed",
        type=int,
        default=None,
        help="Tensor parallelism: shard Linear projections over features "
        "(attention heads / ffn channels).",
    ),
    OptSpec(
        "dp_mode",
        "Distributed",
        choices=_DP,
        default="fsdp",
        help="Data-parallel gradient-sync strategy (none/ddp/fsdp).",
    ),
    OptSpec(
        "dp_cpu_offload",
        "Distributed",
        type=bool,
        default=False,
        help="Offload DP/FSDP parameters, gradients and optimizer states to CPU.",
    ),
    OptSpec("backend", "Distributed", choices=_BACKENDS, help="Distributed backend."),
    OptSpec(
        "process_group_timeout",
        "Distributed",
        type=float,
        default=None,
        help="Seconds a stalled collective may block before the run aborts.",
    ),
    OptSpec("master_addr", "Distributed", help="Master node address."),
    OptSpec("master_port", "Distributed", help="Master node port."),
    OptSpec("device_type", "Distributed", help="Device type."),
    OptSpec(
        "start_method",
        "Distributed",
        choices=_START_METHODS,
        help="Multiprocessing start method.",
    ),
    OptSpec(
        "gradient_checkpointing",
        "Misc",
        type=bool,
        default=False,
        help="Enable activation checkpointing.",
    ),
    OptSpec(
        "compile_mode",
        "Misc",
        choices=["default", "reduce-overhead", "max-autotune"],
        param_decls=("--compile", "compile_mode"),
        help="torch.compile mode. Omit to disable.",
    ),
    OptSpec(
        "dry_run",
        "Misc",
        is_flag=True,
        default=False,
        param_decls=("--dry-run",),
        help="Validate config and print plan, do not train.",
    ),
    OptSpec(
        "schedule_type",
        "LR Schedule",
        choices=_SCHEDULES,
        default="cosine",
        help="LR scheduler.",
    ),
    OptSpec(
        "min_rate",
        "LR Schedule",
        type=float,
        default=0.01,
        help="Minimum LR as fraction of base LR (schedulers decay smoothly to min_rate * base_lr).",
    ),
    OptSpec(
        "cycle_length",
        "LR Schedule",
        type=int,
        default=None,
        help="SGDR first cycle length.",
    ),
    OptSpec(
        "t_mult",
        "LR Schedule",
        type=int,
        default=2,
        help="SGDR cycle length multiplier.",
    ),
    OptSpec(
        "stable_steps",
        "LR Schedule",
        type=int,
        default=None,
        help="WSD stable plateau steps.",
    ),
    OptSpec(
        "decay_steps",
        "LR Schedule",
        type=int,
        default=None,
        help="WSD decay steps.",
    ),
]


_PRECISION_FIELDS = (
    "compute_dtype",
    "master_dtype",
    "export_dtype",
)
_SPECS.extend(
    OptSpec(
        name,
        "Precision",
        default=None,
        choices=["float32", "bfloat16"]
        + (["float16"] if name == "export_dtype" else []),
        help=f"Set precision.{name}.",
    )
    for name in _PRECISION_FIELDS
)


@click.command(
    name="train",
    cls=GroupedCommand,
    help="Start model training (pretrain / SFT / DPO / GRPO).",
    context_settings={"show_default": True},
)
@apply_specs(_SPECS, TrainConfig)
@click.pass_context
def train_command(ctx, config_path, dry_run, metrics, **kwargs):
    """Start model training (pretrain / SFT / DPO / GRPO)."""
    kwargs["metrics"] = metrics
    kwargs["precision"] = None
    structured_blocks = {}
    component_blocks = {}
    callback_specs = []
    explicit_keys: set[str] = set()
    if config_path:
        raw_config = load_yaml_config(config_path)
        allowed_sections = {
            *DEFAULT_YAML_SECTIONS,
            "launcher",
            "activation_checkpointing",
            "callbacks",
            "precision",
            "optimizer",
            "scheduler",
            "dataset",
        }
        # A YAML key is not necessarily a string: `123: ...` loads as an int, and comparing
        # that with the section names raises TypeError instead of naming the offending key.
        # Sort and join by str so a non-string key lands on UsageError too.
        unknown_sections = sorted(
            (key for key in raw_config if key not in allowed_sections), key=str
        )
        if unknown_sections:
            raise click.UsageError(
                f"Unknown top-level config sections: {', '.join(str(k) for k in unknown_sections)} "
                f"(valid sections: {', '.join(sorted(allowed_sections))})"
            )
        for sec in ("launcher", "parallel", "activation_checkpointing"):
            if sec in raw_config and raw_config[sec] is not None:
                if not isinstance(raw_config[sec], dict):
                    raise click.UsageError(f"{sec} must be a mapping")
                structured_blocks[sec] = raw_config[sec]
        callback_specs = raw_config.get("callbacks", [])
        if not isinstance(callback_specs, list):
            raise click.UsageError("callbacks must be a list of component specs")
        if "precision" in raw_config:
            if not isinstance(raw_config["precision"], dict):
                raise click.UsageError("precision must be a mapping")
            kwargs["precision"] = raw_config["precision"]
        for name in ("model", "optimizer", "scheduler", "dataset"):
            block = raw_config.get(name)
            if block is None:
                continue
            if (
                name == "model"
                and isinstance(block, dict)
                and not ({"type", "params"} & block.keys())
            ):
                continue  # Legacy flat model section.
            if not isinstance(block, dict) or "type" not in block:
                raise click.UsageError(f"{name} component requires a type")
            allowed = {"type", "params"}
            unknown = set(block) - allowed
            if unknown:
                raise click.UsageError(
                    f"Unknown {name} component keys: {', '.join(sorted(unknown))}"
                )
            if not isinstance(block.get("params", {}), dict):
                raise click.UsageError(f"{name} component params must be a mapping")
            component_blocks[name] = block
        explicit_keys = {
            key
            for key in kwargs
            if ctx.get_parameter_source(key) is ParameterSource.COMMANDLINE
        }
        kwargs = merge_yaml_into_kwargs(
            raw_config,
            kwargs,
            explicit_keys,
            sections=tuple(
                section
                for section in DEFAULT_YAML_SECTIONS
                if section not in component_blocks and section not in structured_blocks
            ),
            allowed_keys=list(kwargs),
            strict_unknown=True,
        )
    for name, block in component_blocks.items():
        kwargs[f"{name}_spec"] = block

    # Validate & apply structured YAML blocks (launcher, parallel, activation_checkpointing);
    # explicit CLI flags always win over YAML block fields.
    try:
        if "launcher" in structured_blocks:
            l_cfg = LauncherConfig(**structured_blocks["launcher"])
            for f in fields(LauncherConfig):
                if f.name not in explicit_keys:
                    kwargs[f.name] = getattr(l_cfg, f.name)
        if "parallel" in structured_blocks:
            p_cfg = ParallelConfig(**structured_blocks["parallel"])
            flat_map = {
                "dp_size": p_cfg.dp.size,
                "dp_mode": p_cfg.dp.mode,
                "dp_cpu_offload": p_cfg.dp.cpu_offload,
                "pp_size": p_cfg.pp.size,
                "pp_split_points": list(p_cfg.pp.split_points),
                "cp_size": p_cfg.cp.size,
                "tp_size": p_cfg.tp.size,
            }
            for k, v in flat_map.items():
                if k not in explicit_keys:
                    kwargs[k] = v
            kwargs["_parallel_base"] = p_cfg
        if "activation_checkpointing" in structured_blocks:
            ac_cfg = ActivationCheckpointingConfig(
                **structured_blocks["activation_checkpointing"]
            )
            kwargs["_act_ckpt_base"] = ac_cfg
            if "pp_checkpoint_counts" not in explicit_keys:
                kwargs["pp_checkpoint_counts"] = list(ac_cfg.per_stage_layers)
    except (TypeError, ValueError) as error:
        raise click.UsageError(str(error)) from error

    settings = dict(kwargs.get("precision") or {})
    settings.setdefault("compute_dtype", "bfloat16")
    for name in _PRECISION_FIELDS:
        value = kwargs.pop(name, None)
        if value is not None:
            settings[name] = value
    try:
        kwargs["precision"] = asdict(PrecisionConfig(**settings))
    except (TypeError, ValueError) as error:
        raise click.UsageError(str(error)) from error

    required = ["train_type", "param_path"]
    if "dataset" not in component_blocks:
        required.append("data_root_path")
    missing = [k for k in required if kwargs.get(k) is None]
    if missing:
        raise click.UsageError(
            f"Missing required options: {', '.join(missing)}. "
            f"Use --config YAML or provide them directly."
        )

    # Convert tuple back to list
    kwargs["metrics"] = list(kwargs["metrics"])
    kwargs["rollout_devices"] = list(kwargs["rollout_devices"])
    kwargs["tp_size"] = kwargs.pop("tp_size") or 1
    kwargs["cp_size"] = kwargs.pop("cp_size") or 1
    kwargs["dp_size"] = kwargs.pop("dp_size") or 1

    try:
        train(dry_run=dry_run, callbacks=callback_specs, **kwargs)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc


def print_dry_run(config: TrainConfig, param_path: str, resume: bool) -> None:
    """Describe the configuration that execution will actually use."""
    rows = [
        ("Train type", config.strategy),
        ("Model path", param_path),
        ("Model", config.model.type),
        ("Dataset", asdict(config.dataset)),
        ("Optimizer", asdict(config.optimizer)),
        ("Scheduler", asdict(config.scheduler)),
        ("Precision", asdict(config.precision)),
        ("DP mode", config.parallel.dp.mode),
        (
            "DP / PP / CP / TP",
            (
                config.parallel.dp.size,
                config.parallel.pp.size,
                config.parallel.cp.size,
                config.parallel.tp.size,
            ),
        ),
        ("Learner GPUs", config.parallel.nprocs),
        ("Batch/device", config.batch_per_device),
        ("Grad accum", config.grad_accum_steps),
        (
            "Global batch",
            config.batch_per_device * config.grad_accum_steps * config.parallel.dp.size,
        ),
        ("Epochs", config.n_epoch),
        ("Checkpoint dir", config.checkpoint.ckpt_dir),
        ("Checkpoint interval", config.checkpoint.ckpt_interval),
        ("Load state dict", config.checkpoint.state_dict_load_options(resume)),
        ("Resume", resume),
    ]
    if config.parallel.pp.size > 1:
        rows.extend(
            [
                ("PP stages", config.parallel.pp.size),
                ("PP split points", config.parallel.pp.split_points),
                ("Activation ckpt", asdict(config.activation_checkpointing)),
            ]
        )
    if config.callbacks:
        rows.append(("Callbacks", [asdict(spec) for spec in config.callbacks]))
    click.secho("\n=== Training Plan (dry-run) ===", fg="cyan", bold=True)
    for key, value in rows:
        click.echo(f"  {key:<20s} : {value}")


def load_reward_factory(reference) -> Callable:
    return build_reward_factory(reference)


def create_value_model(config, compute_dtype):
    model = ValueModel(config)
    return (
        model
        if compute_dtype is None
        else model.to(dtype=getattr(torch, compute_dtype))
    )


def build_train_config(
    train_type: str, param_path: str, data_root_path=None, **kwargs
) -> TrainConfig:
    """Normalize CLI options without constructing a Trainer or dataset."""
    cycle_length = kwargs.pop("cycle_length")
    decay_steps = kwargs.pop("decay_steps")
    gradient_checkpointing = kwargs.pop("gradient_checkpointing")
    min_rate = kwargs.pop("min_rate")
    schedule_type = kwargs.pop("schedule_type")
    stable_steps = kwargs.pop("stable_steps")
    stride = kwargs.pop("stride")
    t_mult = kwargs.pop("t_mult")
    warmup_ratio = kwargs.pop("warmup_ratio")
    window_size = kwargs.pop("window_size")
    dp_size, cp_size, tp_size = (
        kwargs[name] for name in ("dp_size", "cp_size", "tp_size")
    )
    dp_mode = kwargs["dp_mode"]
    neftune_alpha = kwargs["neftune_alpha"]
    if train_type not in _TRAIN_TYPE:
        raise ValueError(
            f"Invalid train_type '{train_type}'. "
            f"Must be one of: {', '.join(_TRAIN_TYPE)}"
        )
    if not os.path.exists(param_path):
        raise FileNotFoundError(f"Model directory not found: {param_path}")
    if dp_size > 1 and dp_mode == "none":
        raise ValueError("--dp_size > 1 requires --dp_mode to be 'ddp' or 'fsdp'")

    if cp_size > 1:
        if tp_size > 1:
            raise ValueError(
                "--cp_size > 1 combined with --tp_size > 1 is not verified "
                "yet: the ring-attention patch and head-sharded projections "
                "interact on the SDPA inputs"
            )
        if train_type not in ("seq", "sft", "dft"):
            raise ValueError(
                "--cp_size > 1 supports seq (pretrain), sft, and dft only; "
                "reference-model and RL strategies need cross-shard handling"
            )
        if dp_mode not in ("ddp", "fsdp"):
            raise ValueError("--cp_size > 1 requires --dp_mode ddp or fsdp")

    # Load config
    config_path = os.path.join(param_path, "config.json")
    config = ModelConfig.from_file(config_path)
    config.backbone.neftune_alpha = neftune_alpha

    if window_size is None:
        window_size = config.backbone.max_position_embeddings

    asft_kl_coef = kwargs.pop("asft_kl_coef")
    asft_kl_type = kwargs.pop("asft_kl_type")
    grpo_kl_coef = kwargs.pop("grpo_kl_coef")
    strategy_kwargs = {
        "beta": kwargs.pop("dpo_beta"),
        "nll_weight": kwargs.pop("dpo_nll_weight"),
        "label_smoothing": kwargs.pop("label_smoothing"),
        "clip_eps": kwargs.pop("grpo_clip_eps"),
        "clip_eps_low": kwargs.pop("grpo_clip_eps_low"),
        "clip_eps_high": kwargs.pop("grpo_clip_eps_high"),
        "loss_aggregation": kwargs.pop("grpo_loss_aggregation"),
        "overlong_max_len": kwargs.pop("grpo_overlong_max_len"),
        "overlong_buffer_len": kwargs.pop("grpo_overlong_buffer_len"),
        "overlong_penalty_scale": kwargs.pop("grpo_overlong_penalty_scale"),
        "kl_coef": asft_kl_coef if train_type == "asft" else grpo_kl_coef,
        "kl_type": asft_kl_type,
        "group_size": kwargs.pop("group_size"),
        "gamma": kwargs.pop("ppo_gamma"),
        "gae_lambda": kwargs.pop("ppo_gae_lambda"),
        "vf_coef": kwargs.pop("ppo_vf_coef"),
    }
    # CLI defaults cover every strategy; pass only the selected strategy's options.
    accepted = StrategyFactory.option_names(train_type)
    strategy_kwargs = {
        key: value for key, value in strategy_kwargs.items() if key in accepted
    }
    loss_backend = kwargs.pop("loss_backend")
    loss_chunk_size = kwargs.pop("loss_chunk_size")
    if train_type in ("seq", "sft", "dft", "asft"):
        strategy_kwargs["loss_backend"] = loss_backend
        strategy_kwargs["loss_chunk_size"] = loss_chunk_size
    elif loss_backend != "torch" or loss_chunk_size != 512:
        raise ValueError(
            "loss_backend and loss_chunk_size require seq, sft, dft, or asft training"
        )

    reward_reference = kwargs.pop("reward_model", None)
    reward_model_fn = (
        None if reward_reference is None else load_reward_factory(reward_reference)
    )
    if train_type.startswith("online_") and reward_model_fn is None:
        raise ValueError(
            "online training requires --reward_model module:qualified_name"
        )
    precision_raw = kwargs.pop("precision", {"compute_dtype": "bfloat16"})
    precision = (
        precision_raw
        if isinstance(precision_raw, PrecisionConfig)
        else PrecisionConfig(**precision_raw)
    )
    critic_model_fn = None
    if train_type == "online_ppo":
        # The optimizer defaults to the policy's; critic_optimizer_fn can
        # override it in the TrainConfig.
        critic_model_fn = partial(create_value_model, config, precision.compute_dtype)

    executor_kwargs = {}

    model_raw = kwargs.pop("model_spec", None)
    optimizer_raw = kwargs.pop("optimizer_spec", None)
    scheduler_raw = kwargs.pop("scheduler_spec", None)
    model_spec = (
        ComponentSpec(**model_raw)
        if model_raw
        else ComponentSpec(type="autoregressive_lm")
    )
    dataset_raw = kwargs.pop("dataset_spec", None)
    dataset_spec = (
        ComponentSpec(**dataset_raw)
        if dataset_raw is not None
        else ComponentSpec(
            type="packed",
            params={
                "path": data_root_path,
                "train_type": train_type,
                "window_size": window_size,
                "stride": stride,
                "tokenizer_path": param_path,
            },
        )
    )

    optimizer_name = kwargs.pop("optimizer", "muon_adamw")
    optimizer_kwargs = {
        "lr": kwargs.pop("max_lr"),
        "weight_decay": kwargs.pop("weight_decay"),
        "nora_lr": kwargs.pop("nora_lr", 5e-3),
        "nora_beta": kwargs.pop("nora_beta", 0.95),
        "nora_momentum": kwargs.pop("nora_momentum", 0.95),
        "nora_weight_decay": kwargs.pop("nora_weight_decay", 0.0),
        "momentum": kwargs.pop("muon_momentum", 0.95),
        "nesterov": kwargs.pop("muon_nesterov", True),
        "ns_steps": kwargs.pop("muon_ns_steps", 5),
        "reuse_ns_buffers": kwargs.pop("muon_reuse_ns_buffers", False),
        "use_ns_kernels": kwargs.pop("muon_ns_kernels", False),
        "ns_batch_size": kwargs.pop("muon_ns_batch_size", 4),
        "adjust_lr_fn": kwargs.pop("muon_adjust_lr", "match_rms_adamw"),
        "mano_momentum": kwargs.pop("mano_momentum", 0.95),
        "mano_nesterov": kwargs.pop("mano_nesterov", True),
    }
    if optimizer_name == "nora_nadamw":
        optimizer_params = {
            key: optimizer_kwargs[key]
            for key in (
                "lr",
                "weight_decay",
                "nora_lr",
                "nora_beta",
                "nora_momentum",
                "nora_weight_decay",
            )
        }
    elif optimizer_name == "mano_adamw":
        optimizer_params = {
            "lr": optimizer_kwargs["lr"],
            "weight_decay": optimizer_kwargs["weight_decay"],
            "momentum": optimizer_kwargs["mano_momentum"],
            "nesterov": optimizer_kwargs["mano_nesterov"],
        }
    else:
        optimizer_params = {
            key: optimizer_kwargs[key]
            for key in (
                "lr",
                "weight_decay",
                "momentum",
                "nesterov",
                "ns_steps",
                "reuse_ns_buffers",
                "use_ns_kernels",
                "ns_batch_size",
                "adjust_lr_fn",
            )
        }

    if optimizer_raw is not None:
        optimizer_spec = ComponentSpec(**optimizer_raw)
    else:
        optimizer_spec = ComponentSpec(type=optimizer_name, params=optimizer_params)

    if scheduler_raw is not None:
        scheduler_spec = ComponentSpec(**scheduler_raw)
    else:
        schedule_params = {"warmup_ratio": warmup_ratio}
        if min_rate is not None:
            schedule_params["min_rate"] = min_rate
        if schedule_type == "sgdr":
            schedule_params["t_mult"] = t_mult
            if cycle_length:
                schedule_params["cycle_length"] = cycle_length
        elif schedule_type == "wsd":
            if stable_steps:
                schedule_params["stable_steps"] = stable_steps
            if decay_steps:
                schedule_params["decay_steps"] = decay_steps
        scheduler_spec = ComponentSpec(type=schedule_type, params=schedule_params)

    grad_ckpt_targets = (
        ["astrai.model.components.mlp:MLP"] if gradient_checkpointing else []
    )
    compile_mode = kwargs.pop("compile_mode", None)

    load_state_dict = kwargs.pop("load_state_dict", None)
    if isinstance(load_state_dict, str):
        load_state_dict = json.loads(load_state_dict)
    if load_state_dict is None:
        load_state_dict = {}
    if not isinstance(load_state_dict, dict):
        raise ValueError(
            "load_state_dict must be a mapping of component names to booleans"
        )

    def _pop_group(cls, prefix: str = ""):
        out = {}
        for f in fields(cls):
            for key in (f"{prefix}{f.name}", f.name):
                if key in kwargs:
                    out[f.name] = kwargs.pop(key)
                    break
        return cls(**out)

    parallel_base = kwargs.pop("_parallel_base", None)
    launcher_cfg = _pop_group(LauncherConfig)
    dp_kwargs = {}
    if parallel_base is not None:
        dp_kwargs["reshard_after_forward"] = parallel_base.dp.reshard_after_forward
        dp_kwargs["cpu_offload"] = parallel_base.dp.cpu_offload
    dp_kwargs["size"] = kwargs.pop("dp_size", 1)
    dp_kwargs["mode"] = kwargs.pop("dp_mode", "none")
    if "dp_cpu_offload" in kwargs:
        dp_kwargs["cpu_offload"] = kwargs.pop("dp_cpu_offload")
    pp_cfg = PPConfig(
        size=kwargs.pop("pp_size", 1),
        split_points=list(kwargs.pop("pp_split_points", ())),
    )
    cp_cfg = CPConfig(size=kwargs.pop("cp_size", 1))
    tp_kwargs = {}
    if parallel_base is not None:
        tp_kwargs["sequence_parallel"] = parallel_base.tp.sequence_parallel
        tp_kwargs["loss_parallel"] = parallel_base.tp.loss_parallel
    tp_kwargs["size"] = kwargs.pop("tp_size", 1)
    parallel_cfg = ParallelConfig(
        dp=DPConfig(**dp_kwargs),
        pp=pp_cfg,
        cp=cp_cfg,
        tp=TPConfig(**tp_kwargs),
    )
    ac_base = kwargs.pop("_act_ckpt_base", None)
    pp_counts = list(kwargs.pop("pp_checkpoint_counts", ()))
    if ac_base is not None:
        act_ckpt_cfg = ActivationCheckpointingConfig(
            mode=ac_base.mode,
            targets=grad_ckpt_targets or list(ac_base.targets),
            every_n_layers=ac_base.every_n_layers,
            use_reentrant=ac_base.use_reentrant,
            per_stage_layers=pp_counts or list(ac_base.per_stage_layers),
        )
    elif grad_ckpt_targets:
        act_ckpt_cfg = ActivationCheckpointingConfig(
            mode="selective",
            targets=grad_ckpt_targets,
            per_stage_layers=pp_counts,
        )
    elif pp_counts:
        act_ckpt_cfg = ActivationCheckpointingConfig(
            mode="full",
            per_stage_layers=pp_counts,
        )
    else:
        act_ckpt_cfg = ActivationCheckpointingConfig()
    dataloader_cfg = _pop_group(DataLoaderConfig)
    ckpt_kwargs = {
        f.name: kwargs.pop(f.name) for f in fields(CheckpointConfig) if f.name in kwargs
    }
    ckpt_kwargs["load_state_dict"] = load_state_dict
    checkpoint_cfg = CheckpointConfig(**ckpt_kwargs)
    rollout_cfg = _pop_group(RolloutConfig, prefix="rollout_")

    return TrainConfig(
        strategy=train_type,
        dataset=dataset_spec,
        model=model_spec,
        precision=precision,
        optimizer=optimizer_spec,
        scheduler=scheduler_spec,
        launcher=launcher_cfg,
        parallel=parallel_cfg,
        activation_checkpointing=act_ckpt_cfg,
        dataloader=dataloader_cfg,
        checkpoint=checkpoint_cfg,
        rollout=rollout_cfg,
        compile_mode=compile_mode,
        executor_kwargs=executor_kwargs,
        strategy_kwargs=strategy_kwargs,
        **kwargs,
    ), TrainRuntimeDependencies(
        reward_model_fn=reward_model_fn,
        critic_model_fn=critic_model_fn,
    )


def train(param_path: str, resume: bool = False, dry_run: bool = False, **kwargs):
    config, runtime = build_train_config(param_path=param_path, **kwargs)
    if dry_run:
        print_dry_run(config, param_path, resume)
    else:
        trainer = Trainer(config, runtime=runtime)
        trainer.train(param_path=param_path, resume=resume)


if __name__ == "__main__":
    setup_logging()
    train_command()
