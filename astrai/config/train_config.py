import json
from dataclasses import (
    asdict,
    field,
    fields,
    is_dataclass,
)
from math import isfinite
from typing import Any, Dict, List, Literal, Optional

from pydantic import ConfigDict, ValidationInfo, field_validator, model_validator
from pydantic.dataclasses import dataclass

from astrai.config.base import BaseConfig
from astrai.config.rollout import resolve_rollout_devices
from astrai.config.types import (
    STRATEGY_CAPABILITIES,
    ComponentSpec,
    LoRAConfig,
    PrecisionConfig,
)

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


@dataclass(config=ConfigDict(extra="forbid"))
class LauncherConfig(BaseConfig):
    """Process launcher and distributed backend settings (decoupled from parallelism)."""

    backend: str = "nccl"
    device_type: str = "cuda"
    start_method: str = "spawn"
    master_addr: str = "localhost"
    master_port: str = "29500"
    process_group_timeout: Optional[float] = None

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
class DPConfig(BaseConfig):
    """Data-parallel (DDP / FSDP2) settings."""

    mode: str = "none"
    size: int = 1
    reshard_after_forward: bool = False
    cpu_offload: bool = False
    reduce_dtype: Optional[str] = None

    @field_validator("size")
    def _validate_size(cls, v: int) -> int:
        return _check_positive_int(v, "dp.size")

    @field_validator("mode")
    def _validate_mode(cls, v: str) -> str:
        if v not in DP_MODES:
            raise ValueError(f"dp.mode must be one of {sorted(DP_MODES)}, got {v!r}")
        return v

    @field_validator("reduce_dtype")
    def _validate_reduce_dtype(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ("float32", "bfloat16", "float16"):
            raise ValueError(
                f"dp.reduce_dtype must be None, 'float32', 'bfloat16', or 'float16', got {v!r}"
            )
        return v


@dataclass(config=ConfigDict(extra="forbid"))
class PPConfig(BaseConfig):
    """Pipeline-parallel stage settings."""

    size: int = 1
    split_points: List[int] = field(default_factory=list)

    @field_validator("size")
    def _validate_size(cls, v: int) -> int:
        if v < 1:
            raise ValueError("pp.size must be positive")
        return v

    @model_validator(mode="after")
    def _validate_splits(self) -> "PPConfig":
        if self.size == 1 and self.split_points:
            raise ValueError("pipeline layer settings require pp_size > 1")
        if self.split_points and len(self.split_points) != self.size - 1:
            raise ValueError(
                "pp.split_points needs one boundary between adjacent stages"
            )
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class CPConfig(BaseConfig):
    """Context-parallel settings."""

    size: int = 1
    load_balance: bool = False

    @field_validator("size")
    def _validate_size(cls, v: int) -> int:
        return _check_positive_int(v, "cp.size")


@dataclass(config=ConfigDict(extra="forbid"))
class TPConfig(BaseConfig):
    """Tensor-parallel settings."""

    size: int = 1
    sequence_parallel: bool = False
    loss_parallel: bool = False

    @field_validator("size")
    def _validate_size(cls, v: int) -> int:
        return _check_positive_int(v, "tp.size")


@dataclass(config=ConfigDict(extra="forbid"))
class ActivationCheckpointingConfig(BaseConfig):
    """Unified, serializable activation checkpointing policy.

    - ``mode="none"``: disabled.
    - ``mode="full"``: checkpoint layers matching ``every_n_layers`` (or the
      leading ``per_stage_layers[stage]`` layers per stage when specified).
    - ``mode="selective"``: checkpoint modules matching ``targets`` (class name
      such as ``"MLP"`` or qualified path ``"module:QualName"``).
    """

    mode: Literal["none", "full", "selective"] = "none"
    targets: List[str] = field(default_factory=list)
    every_n_layers: int = 1
    use_reentrant: bool = False
    per_stage_layers: List[int] = field(default_factory=list)

    @field_validator("every_n_layers")
    def _validate_every_n_layers(cls, v: int) -> int:
        return _check_positive_int(v, "activation_checkpointing.every_n_layers")

    @field_validator("per_stage_layers")
    def _validate_per_stage_layers(cls, values: List[int]) -> List[int]:
        for v in values:
            _check_non_negative(v, "activation_checkpointing.per_stage_layers")
        return values

    @model_validator(mode="after")
    def _validate_policy(self) -> "ActivationCheckpointingConfig":
        if self.mode == "none" and (self.targets or self.per_stage_layers):
            raise ValueError(
                "activation_checkpointing.targets/per_stage_layers require "
                "mode='full' or mode='selective'"
            )
        if self.mode == "selective" and not self.targets:
            raise ValueError(
                "activation_checkpointing.mode='selective' requires non-empty targets"
            )
        bad = [t for t in self.targets if ":" not in t]
        if bad:
            raise ValueError(
                f"activation_checkpointing.targets must use 'module:QualName' "
                f"format, got {bad}"
            )
        return self


@dataclass(config=ConfigDict(extra="forbid"))
class ParallelConfig(BaseConfig):
    """Orthogonal 4D parallelism topology: world_size = dp x pp x cp x tp."""

    dp: DPConfig = field(default_factory=DPConfig)
    pp: PPConfig = field(default_factory=PPConfig)
    cp: CPConfig = field(default_factory=CPConfig)
    tp: TPConfig = field(default_factory=TPConfig)

    @property
    def nprocs(self) -> int:
        """Total training processes: dp.size x pp.size x cp.size x tp.size."""
        return self.dp.size * self.pp.size * self.cp.size * self.tp.size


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
    max_policy_lag: Optional[int] = None
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 0.9
    max_tokens: int = 1024
    ensure_token_closure: bool = False
    thinking_budget: Optional[int] = None
    enable_thinking: Optional[bool] = None
    dynamic_sampling: bool = False
    dynamic_sampling_max_retries: int = 3
    dynamic_sampling_min_std: float = 1e-6
    val_temperature: Optional[float] = None
    val_top_p: Optional[float] = None
    val_top_k: Optional[int] = None
    val_max_tokens: Optional[int] = None
    val_group_size: Optional[int] = None
    val_thinking_budget: Optional[int] = None
    val_enable_thinking: Optional[bool] = None
    pool_seq_len: Optional[int] = None
    devices: List[str] = field(default_factory=list)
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
            "val_enable_thinking",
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

    launcher: LauncherConfig = field(default_factory=LauncherConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    activation_checkpointing: ActivationCheckpointingConfig = field(
        default_factory=ActivationCheckpointingConfig
    )
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)

    n_epoch: int = 1
    batch_per_device: int = 4
    grad_accum_steps: int = 1
    epoch_tail_policy: Literal["drop", "flush"] = "drop"
    max_grad_norm: Optional[float] = 1.0
    compile_mode: Optional[str] = None
    metrics: List[str] = field(default_factory=lambda: ["loss", "lr", "grad_norm"])
    grad_snr_interval: int = 1
    random_seed: int = 3407
    val_split: Optional[float] = None
    val_step: int = 1000
    neftune_alpha: float = 0.0
    moe_aux_loss_coef: float = 0.01

    executor_kwargs: Dict[str, Any] = field(default_factory=dict)
    strategy_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize JSON-compatible training metadata for checkpoints."""
        values: Dict[str, Any] = {}
        for item in fields(self):
            value = getattr(self, item.name)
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
        if v not in STRATEGY_CAPABILITIES:
            raise ValueError(
                f"strategy must be one of {sorted(STRATEGY_CAPABILITIES)}, got {v!r}"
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
        stage_ckpt = self.activation_checkpointing.per_stage_layers
        if p.pp.size == 1:
            if stage_ckpt:
                raise ValueError("pipeline layer settings require pp_size > 1")
            return self
        if self.strategy not in ("seq", "sft"):
            raise ValueError("pipeline training supports SEQ/SFT strategies only")
        if stage_ckpt and len(stage_ckpt) != p.pp.size:
            raise ValueError("per_stage_layers needs one count per pipeline stage")
        if self.compile_mode or "grad_snr" in self.metrics:
            raise ValueError(
                "pipeline training currently requires eager execution without grad_snr"
            )
        return self

    @model_validator(mode="after")
    def _validate_grad_snr(self):
        if "grad_snr" in self.metrics and (
            self.compile_mode is not None
            or self.strategy not in ("seq", "sft", "dpo")
            or self.rollout.mode != "sync"
        ):
            raise ValueError(
                "grad_snr supports eager offline SEQ/SFT/DPO only; online/compiled paths are unsupported"
            )
        return self

    @model_validator(mode="after")
    def _validate_online_strategy(self) -> "TrainConfig":
        if "grad_accum_dtype" in self.executor_kwargs:
            raise ValueError(
                "Set precision.master_dtype instead of executor_kwargs.grad_accum_dtype"
            )
        capabilities = STRATEGY_CAPABILITIES[self.strategy]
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
                self.launcher.device_type != "cuda"
                or (p.nprocs == 1 and p.dp.mode != "none")
                or (p.nprocs > 1 and p.dp.mode != "ddp")
            ):
                raise ValueError(
                    "async_round requires one CUDA learner with dp_mode='none' "
                    "or multiple CUDA learners with dp_mode='ddp'"
                )
            if p.tp.size != 1 or p.cp.size != 1:
                raise ValueError("async_round does not support TP or CP")
            r.devices = list(resolve_rollout_devices(r.devices, p.nprocs))
            if r.rl_update_epochs != 1:
                raise ValueError("async_round requires rl_update_epochs=1")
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
            if p.nprocs > 1 and p.dp.mode != "ddp":
                raise ValueError(
                    f"multi-process online RL strategy {self.strategy!r} requires "
                    f"dp_mode='ddp', got {p.dp.mode!r}: each rank "
                    f"needs a replicated inference view that can run a different "
                    f"number of rollout forwards without distributed collectives"
                )
        return self
