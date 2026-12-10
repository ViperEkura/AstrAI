import json
from dataclasses import (
    asdict,
    field,
    fields,
    is_dataclass,
)
from dataclasses import (
    dataclass as plain_dataclass,
)
from math import isfinite
from typing import Any, Callable, Dict, List, Literal, Optional, Type

from pydantic import ConfigDict, ValidationInfo, field_validator, model_validator
from pydantic.dataclasses import dataclass

from astrai.config.base import BaseConfig
from astrai.config.rollout import resolve_rollout_devices
from astrai.config.types import (
    ComponentSpec,
    LoRAConfig,
    PrecisionConfig,
    StrategyCapabilities,
)

# StrategyFactory populates this when its implementations are imported.
_STRATEGY_CAPABILITIES: Dict[str, StrategyCapabilities] = {}

DP_MODES = frozenset({"none", "ddp", "fsdp"})
BACKENDS = frozenset({"nccl", "gloo"})
START_METHODS = frozenset({"spawn", "fork", "forkserver"})
_COMPILE_MODES = frozenset({"default", "reduce-overhead", "max-autotune"})
ROLLOUT_MODES = frozenset({"sync", "async_round"})


def _check_positive_int(v: Optional[int], name: str) -> Optional[int]:
    if v is not None and v <= 0:
        raise ValueError(f"{name} must be positive (>= 1), got {v}")
    return v


def _check_positive_float(v: Optional[float], name: str) -> Optional[float]:
    if v is not None and (not isfinite(v) or v <= 0):
        raise ValueError(f"{name} must be finite and positive, got {v}")
    return v


def _check_non_negative(v, name: str):
    if v is not None and ((isinstance(v, float) and not isfinite(v)) or v < 0):
        raise ValueError(f"{name} must be non-negative, got {v}")
    return v


@plain_dataclass(frozen=True)
class _TrainRuntimeDependencies:
    reward_model_fn: Optional[Callable]
    critic_model_fn: Optional[Callable]
    critic_optimizer_fn: Optional[Callable]

    @classmethod
    def capture(cls, config: "TrainConfig") -> "_TrainRuntimeDependencies":
        return cls(
            **{item.name: getattr(config, item.name, None) for item in fields(cls)}
        )


@dataclass(config=ConfigDict(extra="forbid"))
class ParallelConfig(BaseConfig):
    """Distributed parallelism and process-group settings."""

    dp_size: int = 1
    pp_size: int = 1
    pp_split_points: List[int] = field(default_factory=list)
    pp_checkpoint_counts: List[int] = field(default_factory=list)
    cp_size: int = 1
    tp_size: int = 1
    dp_mode: str = "none"
    backend: str = "nccl"
    master_addr: str = "localhost"
    master_port: str = "29500"
    process_group_timeout: Optional[float] = None
    start_method: str = "spawn"
    device_type: str = "cuda"

    @property
    def nprocs(self) -> int:
        """Total training processes: dp_size x cp_size x tp_size x pp_size."""
        return self.dp_size * self.cp_size * self.tp_size * self.pp_size

    @field_validator("dp_size", "cp_size", "tp_size")
    def _validate_positive_int(cls, v: int, info: ValidationInfo) -> int:
        return _check_positive_int(v, info.field_name)

    @field_validator("pp_size")
    def _validate_pp_size(cls, v: int) -> int:
        if v < 1:
            raise ValueError("pp_size must be positive")
        return v

    @field_validator("dp_mode")
    def _validate_dp_mode(cls, v: str) -> str:
        if v not in DP_MODES:
            raise ValueError(f"dp_mode must be one of {sorted(DP_MODES)}, got {v!r}")
        return v

    @field_validator("backend")
    def _validate_backend(cls, v: str) -> str:
        if v not in BACKENDS:
            raise ValueError(f"backend must be one of {sorted(BACKENDS)}, got {v!r}")
        return v

    @field_validator("start_method")
    def _validate_start_method(cls, v: str) -> str:
        if v not in START_METHODS:
            raise ValueError(
                f"start_method must be one of {sorted(START_METHODS)}, got {v!r}"
            )
        return v


@dataclass(config=ConfigDict(extra="forbid"))
class DataLoaderConfig(BaseConfig):
    """DataLoader worker and memory-pinning settings."""

    num_workers: int = 0
    prefetch_factor: Optional[int] = None
    pin_memory: bool = False

    @field_validator("num_workers")
    def _validate_num_workers(cls, v: int, info: ValidationInfo) -> int:
        return _check_non_negative(v, info.field_name)


@dataclass(config=ConfigDict(extra="forbid"))
class CheckpointConfig(BaseConfig):
    """Checkpoint persistence and resume settings."""

    ckpt_dir: str = "./checkpoint"
    ckpt_interval: int = 5000
    start_epoch: int = 0
    start_samples: int = 0
    load_state_dict: Dict[str, bool] = field(default_factory=dict)
    save_reference_model: bool = True
    allow_reference_reanchor: bool = False

    @field_validator("ckpt_interval")
    def _validate_ckpt_interval(cls, v: int, info: ValidationInfo) -> int:
        return _check_positive_int(v, info.field_name)

    @field_validator("load_state_dict")
    def _validate_load_state_dict(cls, value: Dict[str, bool]) -> Dict[str, bool]:
        unknown = set(value) - {"model", "optimizer", "scheduler"}
        if unknown:
            raise ValueError(f"Unknown load_state_dict components: {sorted(unknown)}")
        return value

    def state_dict_load_options(self, resume: bool = False) -> Dict[str, bool]:
        """Resolve omitted component flags for a new stage or a full resume."""
        return {
            "model": True,
            "optimizer": True,
            "scheduler": resume,
            **self.load_state_dict,
        }


@dataclass(config=ConfigDict(extra="forbid"))
class RolloutConfig(BaseConfig):
    """Online RL rollout sampling, worker layout, and update settings."""

    mode: str = "sync"
    interval: int = 512
    max_policy_lag: Optional[int] = None
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 0.9
    max_tokens: int = 1024
    ensure_token_closure: bool = False
    thinking_budget: Optional[int] = None
    dynamic_sampling: bool = False
    dynamic_sampling_max_retries: int = 3
    dynamic_sampling_min_std: float = 1e-6
    val_temperature: Optional[float] = None
    val_top_p: Optional[float] = None
    val_top_k: Optional[int] = None
    val_max_tokens: Optional[int] = None
    val_group_size: Optional[int] = None
    val_thinking_budget: Optional[int] = None
    pool_seq_len: Optional[int] = None
    device: Optional[str] = None
    devices: List[str] = field(default_factory=list)
    val_device: Optional[str] = None
    worker_timeout_s: float = 600.0
    startup_timeout_s: float = 300.0
    weight_timeout_s: float = 600.0
    async_train_microbatch_prompts: int = 1
    rl_update_epochs: int = 1
    rl_minibatch_prompts: Optional[int] = None
    gradient_chunked_logprobs: bool = False

    @field_validator("mode")
    def _validate_mode(cls, v: str) -> str:
        if v not in ROLLOUT_MODES:
            raise ValueError(f"rollout_mode must be one of {sorted(ROLLOUT_MODES)}")
        return v

    @field_validator(
        "interval",
        "max_tokens",
        "thinking_budget",
        "dynamic_sampling_max_retries",
        "rl_update_epochs",
        "async_train_microbatch_prompts",
        "val_max_tokens",
        "val_group_size",
        "val_thinking_budget",
        "pool_seq_len",
        "rl_minibatch_prompts",
    )
    def _validate_positive_int(
        cls, v: Optional[int], info: ValidationInfo
    ) -> Optional[int]:
        return _check_positive_int(v, info.field_name)

    @field_validator(
        "temperature",
        "worker_timeout_s",
        "startup_timeout_s",
        "weight_timeout_s",
    )
    def _validate_positive_float(
        cls, v: Optional[float], info: ValidationInfo
    ) -> Optional[float]:
        return _check_positive_float(v, info.field_name)

    @field_validator("top_p", "val_top_p")
    def _validate_top_p(
        cls, v: Optional[float], info: ValidationInfo
    ) -> Optional[float]:
        if v is not None and not 0 < v <= 1:
            raise ValueError(f"{info.field_name} must be in (0, 1], got {v}")
        return v

    @field_validator(
        "top_k",
        "max_policy_lag",
        "dynamic_sampling_min_std",
        "val_top_k",
        "val_temperature",
    )
    def _validate_non_negative(cls, v, info: ValidationInfo):
        return _check_non_negative(v, info.field_name)

    @field_validator("device", "val_device")
    def _validate_device(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not v.strip():
            raise ValueError("rollout device must be a device string or None")
        return v

    def val_overrides(self) -> Dict[str, Any]:
        """Only the validation sampling fields explicitly set by the user."""
        overrides: Dict[str, Any] = {}
        for name in (
            "val_temperature",
            "val_top_p",
            "val_top_k",
            "val_max_tokens",
            "val_group_size",
            "val_thinking_budget",
        ):
            value = getattr(self, name)
            if value is not None:
                overrides[name.removeprefix("val_")] = value
        return overrides


@dataclass(config=ConfigDict(arbitrary_types_allowed=True, extra="forbid"))
class TrainConfig(BaseConfig):
    """Training configuration with grouped parallel, dataloader, checkpoint, and rollout settings."""

    strategy: str
    dataset: ComponentSpec
    model: ComponentSpec
    optimizer: ComponentSpec
    scheduler: ComponentSpec
    precision: PrecisionConfig = field(default_factory=PrecisionConfig)
    callbacks: List[ComponentSpec] = field(default_factory=list)
    lora: Optional[LoRAConfig] = None

    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)

    n_epoch: int = 1
    batch_per_device: int = 4
    grad_accum_steps: int = 1
    epoch_tail_policy: Literal["drop", "flush"] = "drop"
    max_grad_norm: Optional[float] = 1.0
    gradient_checkpointing_modules: List[Type] = field(default_factory=list)
    compile_mode: Optional[str] = None
    metrics: List[str] = field(default_factory=lambda: ["loss", "lr", "grad_norm"])
    grad_snr_interval: int = 1
    random_seed: int = 3407
    val_split: Optional[float] = None
    val_step: int = 1000
    neftune_alpha: float = 0.0
    moe_aux_loss_coef: float = 0.01

    reward_model_fn: Optional[Callable] = None
    critic_model_fn: Optional[Callable] = None
    critic_optimizer_fn: Optional[Callable] = None
    executor_kwargs: Dict[str, Any] = field(default_factory=dict)
    strategy_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize JSON-compatible training metadata for checkpoints."""
        values: Dict[str, Any] = {}
        runtime_names = {item.name for item in fields(_TrainRuntimeDependencies)}
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in runtime_names and value is not None:
                continue
            if is_dataclass(value):
                value = asdict(value)
            elif isinstance(value, tuple):
                value = list(value)
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                continue
            values[item.name] = value
        return values

    @field_validator("strategy")
    def _validate_strategy(cls, v: str) -> str:
        if v not in _STRATEGY_CAPABILITIES:
            raise ValueError(
                f"strategy must be one of {sorted(_STRATEGY_CAPABILITIES)}, got {v!r}"
            )
        return v

    @field_validator("compile_mode")
    def _validate_compile_mode(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in _COMPILE_MODES:
            raise ValueError(
                f"compile_mode must be one of {sorted(_COMPILE_MODES)} or None, got {v!r}"
            )
        return v

    @field_validator(
        "n_epoch",
        "batch_per_device",
        "grad_accum_steps",
        "grad_snr_interval",
        "val_step",
    )
    def _validate_positive_int(
        cls, v: Optional[int], info: ValidationInfo
    ) -> Optional[int]:
        return _check_positive_int(v, info.field_name)

    @field_validator("max_grad_norm")
    def _validate_positive_float(
        cls, v: Optional[float], info: ValidationInfo
    ) -> Optional[float]:
        return _check_positive_float(v, info.field_name)

    @field_validator("neftune_alpha", "moe_aux_loss_coef")
    def _validate_non_negative(cls, v, info: ValidationInfo):
        return _check_non_negative(v, info.field_name)

    @field_validator("val_split")
    def _validate_val_split(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not 0 < v < 1:
            raise ValueError(f"val_split must be in (0, 1) or None, got {v}")
        return v

    @field_validator("strategy_kwargs")
    def _validate_strategy_kwargs(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        reserved = {
            "moe_aux_loss_coef",
            "rl_update_epochs",
            "rl_minibatch_prompts",
            "rollout_temperature",
            "gradient_chunked_logprobs",
        }
        duplicates = sorted(reserved.intersection(values))
        if duplicates:
            raise ValueError(
                f"set these parameters on TrainConfig, not strategy_kwargs: {', '.join(duplicates)}"
            )
        if "group_size" in values:
            group_size = values["group_size"]
            if (
                isinstance(group_size, bool)
                or not isinstance(group_size, int)
                or group_size < 1
            ):
                raise ValueError("group_size must be a positive integer")
        return values

    @model_validator(mode="after")
    def _validate_pipeline(self):
        p = self.parallel
        if p.pp_size == 1:
            if p.pp_split_points or p.pp_checkpoint_counts:
                raise ValueError("pipeline layer settings require pp_size > 1")
            return self
        if (
            self.strategy != "seq"
            or p.cp_size != 1
            or p.tp_size != 1
            or p.dp_mode == "fsdp"
        ):
            raise ValueError(
                "pipeline pretraining supports SEQ with none/DDP and CP=TP=1"
            )
        if self.grad_accum_steps < p.pp_size:
            raise ValueError("fixed-shape 1F1B requires grad_accum_steps >= pp_size")
        if p.pp_split_points and len(p.pp_split_points) != p.pp_size - 1:
            raise ValueError(
                "pp_split_points needs one boundary between adjacent stages"
            )
        if p.pp_checkpoint_counts and len(p.pp_checkpoint_counts) != p.pp_size:
            raise ValueError("pp_checkpoint_counts needs one count per pipeline stage")
        if self.compile_mode or "grad_snr" in self.metrics:
            raise ValueError(
                "pipeline training currently requires eager execution without grad_snr"
            )
        return self

    @model_validator(mode="after")
    def _validate_grad_snr(self):
        p = self.parallel
        if "grad_snr" in self.metrics and (
            p.cp_size != 1
            or p.tp_size != 1
            or p.dp_mode not in ("none", "ddp")
            or self.compile_mode is not None
            or self.strategy not in ("seq", "sft", "dpo")
            or self.rollout.mode != "sync"
        ):
            raise ValueError(
                "grad_snr supports eager offline SEQ/SFT/DPO with none/DDP only; CP/TP/FSDP/online/compiled paths are unsupported"
            )
        return self

    @model_validator(mode="after")
    def _validate_online_strategy(self) -> "TrainConfig":
        if "grad_accum_dtype" in self.executor_kwargs:
            raise ValueError(
                "Set precision.gradient_dtype instead of executor_kwargs.grad_accum_dtype"
            )
        capabilities = _STRATEGY_CAPABILITIES[self.strategy]
        if self.strategy_kwargs.get("group_size", 4) < capabilities.min_group_size:
            raise ValueError(
                f"{self.strategy} group_size must be >= {capabilities.min_group_size}"
            )
        p = self.parallel
        r = self.rollout
        if r.mode == "async_round":
            if not capabilities.async_round:
                raise ValueError("async_round currently supports online_grpo only")
            if (
                p.device_type != "cuda"
                or (p.nprocs == 1 and p.dp_mode != "none")
                or (p.nprocs > 1 and p.dp_mode != "ddp")
            ):
                raise ValueError(
                    "async_round requires one CUDA learner with dp_mode='none' "
                    "or multiple CUDA learners with dp_mode='ddp'"
                )
            if p.tp_size != 1 or p.cp_size != 1:
                raise ValueError("async_round does not support TP or CP")
            if r.device is not None or r.val_device is not None:
                raise ValueError(
                    "async_round uses rollout_devices, not rollout_device "
                    "or rollout_val_device"
                )
            r.devices = list(resolve_rollout_devices(r.devices, p.nprocs))
            if r.interval != 1 or r.rl_update_epochs != 1:
                raise ValueError(
                    "async_round requires rollout_interval=1 and rl_update_epochs=1"
                )
            if r.rl_minibatch_prompts is not None or self.grad_accum_steps != 1:
                raise ValueError(
                    "async_round uses async_train_microbatch_prompts and "
                    "requires grad_accum_steps=1"
                )
            if r.max_policy_lag not in (None, 1):
                raise ValueError("async_round requires rollout_max_policy_lag=1")
            if r.max_policy_lag is None:
                r.max_policy_lag = 1
            if (
                self.dataset.params.get("val_path") is not None
                or self.val_split is not None
            ):
                raise ValueError("async_round validation is not supported yet")
        if capabilities.online:
            if self.reward_model_fn is None:
                raise ValueError(
                    f"reward_model_fn is required for online RL strategy "
                    f"{self.strategy!r}"
                )
            if capabilities.critic and self.critic_model_fn is None:
                raise ValueError(
                    f"critic_model_fn is required for strategy {self.strategy!r}"
                )
            if p.nprocs > 1 and p.dp_mode != "ddp":
                raise ValueError(
                    f"multi-process online RL strategy {self.strategy!r} requires "
                    f"dp_mode='ddp', got {p.dp_mode!r}: each rank "
                    f"needs a replicated inference view that can run a different "
                    f"number of rollout forwards without distributed collectives"
                )
            if r.max_policy_lag is not None and r.max_policy_lag < r.interval - 1:
                raise ValueError(
                    f"rollout_max_policy_lag={r.max_policy_lag} "
                    f"cannot be below rollout_interval - 1 = "
                    f"{r.interval - 1}: the replay cache reuses "
                    f"rollouts up to that lag, so a tighter bound guarantees "
                    f"a fatal RolloutVersionError mid-training"
                )
        return self
