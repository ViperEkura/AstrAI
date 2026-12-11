"""Assemble single-node online rollout backends for an existing training context."""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Type

import torch

from astrai.config.inference_config import load_generation_config
from astrai.config.rollout import resolve_rollout_devices
from astrai.config.train_config import TrainConfig
from astrai.parallel.executor import BaseExecutor
from astrai.trainer.backend import ColocatedBackend, P2PCopyPublisher, ReplicaBackend
from astrai.trainer.components import build_model_component
from astrai.trainer.rollout import (
    RolloutEvaluator,
    RolloutGenerator,
    RolloutRunner,
    SamplingParams,
)
from astrai.trainer.rollout.async_round import AsyncRoundCoordinator
from astrai.trainer.rollout.types import ResolvedAsyncRolloutConfig
from astrai.trainer.strategy import StrategyFactory

if TYPE_CHECKING:
    from astrai.trainer.context import TrainContext


def _validate_cuda_device(name: str, value: Optional[str]) -> Optional[str]:
    if value is None or not value.startswith("cuda"):
        return value
    count = torch.cuda.device_count()
    if count == 0:
        raise ValueError(f"{name}={value!r} but no CUDA device is available")
    if ":" in value and int(value.split(":", 1)[1]) >= count:
        raise ValueError(f"{name}={value!r} exceeds available CUDA devices ({count})")
    return value


def resolve_async_rollout(
    config: TrainConfig,
    learner_device: torch.device,
    params: SamplingParams,
    max_seq_len: Optional[int],
    sample_cursor: int,
    rank: int = 0,
    world_size: int = 1,
) -> ResolvedAsyncRolloutConfig:
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("invalid async_round learner rank or world_size")
    devices = resolve_rollout_devices(config.rollout.devices, world_size)
    for device in devices:
        _validate_cuda_device("rollout_devices", device)
    if learner_device.type != "cuda" or learner_device.index is None:
        raise ValueError("async_round learner must use an indexed CUDA device")
    if sample_cursor < 0 or sample_cursor % world_size:
        raise ValueError("async_round global sample cursor must divide by world_size")
    if learner_device != torch.device(f"cuda:{rank}"):
        raise ValueError("async_round learner device must match its training rank")
    if params.group_size < 2:
        raise ValueError("online_grpo group_size must be >= 2")
    assigned = devices[rank::world_size]
    return ResolvedAsyncRolloutConfig(
        learner_device=str(learner_device),
        devices=assigned,
        params=params,
        max_seq_len=max_seq_len,
        max_prompts_per_worker=max(
            1, (config.batch_per_device + len(assigned) - 1) // len(assigned)
        ),
        startup_timeout_s=config.rollout.startup_timeout_s,
        generation_timeout_s=config.rollout.worker_timeout_s,
        weight_timeout_s=config.rollout.weight_timeout_s,
        max_policy_lag=config.rollout.max_policy_lag,
        random_seed=config.random_seed,
        sample_cursor=sample_cursor // world_size,
        learner_rank=rank if world_size > 1 else None,
    )


def _build_replica(
    context: "TrainContext",
    inference_model,
    tokenizer,
    model_factory: Optional[Callable],
    create_ref_model: Callable,
    device: str,
    max_batch_size: int,
    max_seq_len: Optional[int],
    policy_version: int,
) -> ReplicaBackend:
    model = create_ref_model(
        model_fn=model_factory,
        executor=context.executor,
        model=context.model,
        device=device,
    )
    if model is None:
        raise RuntimeError(f"cannot build rollout replica on {device!r}")
    model.to(dtype=next(context.model.parameters()).dtype)
    model.generation_config = dict(inference_model.generation_config)
    return ReplicaBackend(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        policy_version=policy_version,
        enable_cuda_graph=True,
    )


def _configure_async_round(
    context: "TrainContext",
    cfg: TrainConfig,
    inference_model,
    train_device: torch.device,
    params: SamplingParams,
    max_seq_len: Optional[int],
    policy_version: int,
    param_path: Optional[str],
    model_factory: Optional[Callable],
) -> None:
    if str(getattr(inference_model.config, "ffn_type", "mlp")) == "moe":
        raise ValueError(
            "async_round currently supports dense models only: MoE auxiliary "
            "loss is not equivalent across learner microbatches"
        )
    resolved = resolve_async_rollout(
        cfg,
        train_device,
        params,
        max_seq_len,
        context.consumed_samples,
        rank=getattr(context, "rank", 0),
        world_size=getattr(context, "dp_size", 1),
    )
    coordinator = AsyncRoundCoordinator(
        config=resolved,
        source=inference_model,
        model_fn=model_factory,
        param_path=param_path,
        reward_model=cfg.reward_model_fn(),
        policy_version=policy_version,
        model_dtype=next(context.model.parameters()).dtype,
    )
    context.rollout = RolloutRunner(coordinator=coordinator)


def configure_rollout(
    context: "TrainContext",
    config: TrainConfig,
    param_path: Optional[str],
    strategy_kwargs: Dict,
    create_ref_model: Callable,
    validate: Callable[[BaseExecutor], None],
    engine_core_cls: Type,
    tokenizer_cls: Type,
    model_factory: Optional[Callable] = None,
) -> None:
    cfg = config
    if not StrategyFactory.capabilities(cfg.strategy).online:
        return
    if not context.strategy.supports_online():
        raise ValueError(f"Strategy '{cfg.strategy}' does not support online rollout")
    if model_factory is None and getattr(cfg, "model", None) is not None:
        model_factory = partial(
            build_model_component,
            cfg.model,
            cfg.precision.compute_dtype,
            getattr(context, "model_config", {}),
        )
    validate(context.executor)

    inference_model = context.executor.model_for_inference(context.model)
    inference_model.generation_config = (
        load_generation_config(param_path)
        if param_path
        else getattr(inference_model, "generation_config", {})
    )
    tokenizer = tokenizer_cls.from_pretrained(param_path)
    group_size = getattr(
        context.strategy, "group_size", strategy_kwargs.get("group_size", 1)
    )
    policy_version = (
        context.checkpoint.meta.get("policy_version", context.optimizer_step)
        if context.checkpoint is not None
        else context.optimizer_step
    )
    max_seq_len = getattr(inference_model.config, "max_position_embeddings", None)
    if cfg.rollout.pool_seq_len is not None:
        max_seq_len = (
            min(max_seq_len, cfg.rollout.pool_seq_len)
            if max_seq_len is not None
            else cfg.rollout.pool_seq_len
        )
    train_device = next(context.model.parameters()).device
    params = SamplingParams(
        max_tokens=cfg.rollout.max_tokens,
        group_size=group_size,
        temperature=cfg.rollout.temperature,
        top_k=cfg.rollout.top_k,
        top_p=cfg.rollout.top_p,
        ensure_token_closure=cfg.rollout.ensure_token_closure,
        thinking_budget=cfg.rollout.thinking_budget,
    )
    if cfg.rollout.mode == "async_round":
        _configure_async_round(
            context,
            cfg,
            inference_model,
            train_device,
            params,
            max_seq_len,
            policy_version,
            param_path,
            model_factory,
        )
        return

    rollout_device = _validate_cuda_device("rollout_device", cfg.rollout.device)
    val_device = _validate_cuda_device("rollout_val_device", cfg.rollout.val_device)
    batch_capacity = group_size * max(1, cfg.batch_per_device)
    publishers: List = []

    if rollout_device is None:
        train_backend = ColocatedBackend(
            engine_core_cls(
                model=inference_model,
                tokenizer=tokenizer,
                max_batch_size=batch_capacity,
                max_seq_len=max_seq_len,
                policy_version=policy_version,
            )
        )
    else:
        train_backend = _build_replica(
            context,
            inference_model,
            tokenizer,
            model_factory,
            create_ref_model,
            rollout_device,
            batch_capacity,
            max_seq_len,
            policy_version,
        )
        publishers.append(P2PCopyPublisher(train_backend))

    generator = RolloutGenerator(
        backend=train_backend,
        tokenizer=tokenizer,
        params=params,
        output_device=train_device,
    )
    reward_model = cfg.reward_model_fn()
    val_params = replace(generator.params, **cfg.rollout.val_overrides())
    if val_device is None:
        val_generator = generator
    else:
        val_backend = _build_replica(
            context,
            inference_model,
            tokenizer,
            model_factory,
            create_ref_model,
            val_device,
            val_params.group_size * max(1, cfg.batch_per_device),
            max_seq_len,
            policy_version,
        )
        publishers.append(P2PCopyPublisher(val_backend))
        val_generator = RolloutGenerator(
            backend=val_backend,
            tokenizer=tokenizer,
            params=val_params,
            output_device=train_device,
        )

    context.val_evaluator = RolloutEvaluator(
        generator=val_generator, reward_model=reward_model, params=val_params
    )
    context.rollout = RolloutRunner(
        generator=generator,
        reward_model=reward_model,
        rollout_interval=cfg.rollout.interval,
        max_policy_lag=cfg.rollout.max_policy_lag,
        publishers=publishers,
        dynamic_sampling=cfg.rollout.dynamic_sampling,
        dynamic_sampling_max_retries=cfg.rollout.dynamic_sampling_max_retries,
        dynamic_sampling_min_std=cfg.rollout.dynamic_sampling_min_std,
    )
