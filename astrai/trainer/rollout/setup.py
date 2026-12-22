"""Assemble single-node online rollout backends for an existing training context."""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Callable, Dict, Optional, Type

import torch

from astrai.config.inference_config import load_generation_config
from astrai.config.rollout import resolve_rollout_devices
from astrai.config.train_config import TrainConfig
from astrai.inference.types import EngineConfig
from astrai.parallel import BaseExecutor
from astrai.torch_utils import resolve_dtype
from astrai.trainer.backend import ColocatedBackend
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
    available = torch.cuda.device_count()
    if any(torch.device(name).index >= available for name in devices):
        raise ValueError(f"rollout_devices exceed available CUDA devices ({available})")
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
    reward_model_fn: Optional[Callable],
) -> None:
    if inference_model.config.backbone.ffn_type == "moe":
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
        rank=context.rank,
        world_size=context.dp_size,
    )
    coordinator = AsyncRoundCoordinator(
        config=resolved,
        source=inference_model,
        model_fn=model_factory,
        param_path=param_path,
        reward_model=reward_model_fn(),
        policy_version=policy_version,
        model_dtype=(
            resolve_dtype(cfg.precision.compute_dtype)
            if cfg.precision.compute_dtype is not None
            else next(context.model.parameters()).dtype
        ),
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
    reward_model_fn: Optional[Callable] = None,
) -> None:
    cfg = config
    if not StrategyFactory.capabilities(cfg.strategy).online:
        return
    if not context.strategy.supports_online():
        raise ValueError(f"Strategy '{cfg.strategy}' does not support online rollout")
    if model_factory is None:
        model_factory = partial(
            build_model_component,
            cfg.model,
            cfg.precision.compute_dtype,
            context.model_config,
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
    max_seq_len = inference_model.config.backbone.max_position_embeddings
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
        enable_thinking=cfg.rollout.enable_thinking,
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
            reward_model_fn,
        )
        return

    batch_capacity = group_size * max(1, cfg.batch_per_device)
    engine_dtype = (
        resolve_dtype(cfg.precision.compute_dtype)
        if cfg.precision.compute_dtype is not None
        else None
    )
    train_backend = ColocatedBackend(
        engine_core_cls(
            model=inference_model,
            config=EngineConfig(
                max_batch_size=batch_capacity,
                max_seq_len=max_seq_len,
                dtype=engine_dtype,
                policy_version=policy_version,
            ),
        )
    )
    generator = RolloutGenerator(
        backend=train_backend,
        tokenizer=tokenizer,
        params=params,
        output_device=train_device,
    )
    reward_model = reward_model_fn()
    val_params = replace(generator.params, **cfg.rollout.val_overrides())
    context.val_evaluator = RolloutEvaluator(
        generator=generator, reward_model=reward_model, params=val_params
    )
    context.rollout = RolloutRunner(
        generator=generator,
        reward_model=reward_model,
        max_policy_lag=cfg.rollout.max_policy_lag or 0,
        dynamic_sampling=cfg.rollout.dynamic_sampling,
        dynamic_sampling_max_retries=cfg.rollout.dynamic_sampling_max_retries,
        dynamic_sampling_min_std=cfg.rollout.dynamic_sampling_min_std,
    )
