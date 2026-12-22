"""Assemble a training context from the config, the checkpoint, and the runtime."""

import logging
from functools import partial
from pathlib import Path
from typing import Callable, Dict, Optional, Self, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer

from astrai.config.train_config import TrainConfig
from astrai.inference.core.loop import EngineLoop
from astrai.model.automodel import validate_model_state_dict
from astrai.model.components.lora import LoRALinear, inject_lora
from astrai.model.transformer import init_module_weights
from astrai.parallel import (
    BaseExecutor,
    CPState,
    ExecutorFactory,
    LossReduction,
    ParallelTopology,
    broadcast_state_dict,
    build_topology,
    get_current_device,
    get_rank,
    get_world_size,
    parallelize_model,
    strip_compile_prefix,
    validate_parallel_plan,
)
from astrai.parallel.runtime.engine import build_step_schedule, supports_main_grad
from astrai.parallel.runtime.gradients import MainGradientAccumulator
from astrai.tokenize import AutoTokenizer
from astrai.torch_utils import resolve_dtype
from astrai.trainer.callbacks.metric_util import GradSNRTracker
from astrai.trainer.components import (
    build_dataloader,
    build_dataset_component,
    build_model_component,
    build_optimizer_component,
    build_scheduler_component,
    create_ref_model,
    stop_loader_workers,
)
from astrai.trainer.context.metric import MetricHistory
from astrai.trainer.context.resume import PreloadedState, ResumeLoader
from astrai.trainer.context.state import (
    TrainContext,
    TrainRuntimeDependencies,
)
from astrai.trainer.optional_extras import (
    component_extra_keys,
    load_component_extra,
    require_component_extras,
    restore_extras,
)
from astrai.trainer.rollout.setup import configure_rollout
from astrai.trainer.strategy import StrategyFactory

logger = logging.getLogger(__name__)


class TrainContextBuilder:
    def __init__(
        self,
        config: TrainConfig,
        *,
        runtime: Optional[TrainRuntimeDependencies] = None,
        reward_model_fn: Optional[Callable] = None,
        critic_model_fn: Optional[Callable] = None,
        critic_optimizer_fn: Optional[Callable] = None,
    ):
        self.config = config
        self.runtime = TrainRuntimeDependencies.resolve(
            runtime,
            reward_model_fn=reward_model_fn,
            critic_model_fn=critic_model_fn,
            critic_optimizer_fn=critic_optimizer_fn,
        )
        self.runtime.validate_for(config)
        self._param_path: Optional[str] = None
        self._resume: bool = False
        self._topology: Optional[ParallelTopology] = None

    def _uses_fsdp2_mp(self) -> bool:
        """Whether FSDP2 / DTensor replicate owns compute/reduce mixed precision."""
        cfg = self.config
        if get_world_size() <= 1:
            return False
        if cfg.parallel.dp.mode == "fsdp":
            return True
        return cfg.parallel.dp.mode == "ddp" and cfg.parallel.tp.size > 1

    def _model_param_dtype(self) -> Optional[str]:
        if self._uses_fsdp2_mp():
            return self.config.precision.master_dtype
        return self.config.precision.compute_dtype

    def _instantiate_model(self, model_config: Dict) -> nn.Module:
        return build_model_component(
            self.config.model, self._model_param_dtype(), model_config
        )

    def _instantiate_optimizer(self, model: nn.Module):
        return build_optimizer_component(
            self.config.optimizer,
            model,
            self.config.precision,
            process_group=self.config.executor_kwargs.get(
                "process_group",
                self._topology.dp_group if self._topology is not None else None,
            ),
        )

    def _instantiate_scheduler(self, optimizer, dataset_len: int):
        return build_scheduler_component(
            self.config.scheduler,
            optimizer,
            dataset_len,
            self.config,
        )

    def with_param_path(self, param_path: Optional[str], resume: bool = False) -> Self:
        self._param_path = param_path
        self._resume = resume
        return self

    def build(self) -> TrainContext:
        if (
            self.config.rollout.mode == "async_round"
            and get_world_size() != self.config.parallel.nprocs
        ):
            raise ValueError("async_round world_size must match configured nprocs")
        # Resolve the (pp, dp, cp, tp) rank layout before anything consumes it.
        self._topology = build_topology(
            cp_size=self.config.parallel.cp.size,
            tp_size=self.config.parallel.tp.size,
            device_type=self.config.launcher.device_type,
            pp_size=self.config.parallel.pp.size,
        )
        validate_parallel_plan(self.config)

        # Resolve persisted state.
        preloaded_state = self._load_preloaded_state()
        validate_parallel_plan(self.config, preloaded_state.model_config)

        # Build the core training components and restore their persisted state.
        executor = self._create_executor()
        self._validate_rollout_configuration(executor)
        context = self._create_context(preloaded_state, executor)
        try:
            self._create_datasets(context)
            if self._resume and context.checkpoint is not None:
                saved_len = context.checkpoint.meta["dataset_len"]
                if context.dataset_len != saved_len:
                    raise ValueError(
                        f"Cannot resume: dataset length changed from {saved_len} "
                        f"to {context.dataset_len}"
                    )
            self._prepare_model(context, executor, preloaded_state)
            self._restore_optimizer_state(context, preloaded_state)
            self._create_dataloaders(context, context.dataset, context.val_dataset)

            # Strategies depend on the prepared model; online rollout depends on both.
            strategy_kwargs = self._create_strategy(context, executor)
            self._configure_rollout(context, strategy_kwargs)
            return context
        except BaseException:
            if context.rollout is not None:
                try:
                    context.rollout.close()
                except BaseException:
                    logger.exception(
                        "Failed to close rollout after training build error"
                    )
            raise

    def _create_executor(self) -> BaseExecutor:
        from astrai.parallel.runtime.dp import build_fsdp_mp_policy

        cfg = self.config
        kwargs = dict(cfg.executor_kwargs)
        uses_fsdp2_mp = self._uses_fsdp2_mp()
        if uses_fsdp2_mp:
            kwargs.setdefault(
                "mp_policy",
                build_fsdp_mp_policy(
                    cfg.precision.compute_dtype,
                    cfg.precision.gradient_dtype,
                ),
            )
        elif cfg.parallel.dp.mode in ("none", "ddp"):
            kwargs["grad_accum_dtype"] = cfg.precision.gradient_dtype

        if cfg.parallel.dp.mode == "fsdp":
            kwargs.setdefault(
                "reshard_after_forward", cfg.parallel.dp.reshard_after_forward
            )

        if self._topology is not None and self._topology.mesh is not None:
            # Restrict DP gradient sync to the contiguous dp_cp domain so TP
            # shards and PP stages never mix while CP peers still reduce together.
            if cfg.parallel.dp.mode == "fsdp":
                kwargs.setdefault("mesh", self._topology.dp_cp_mesh)
            elif cfg.parallel.dp.mode == "ddp":
                if self._topology.tp_size > 1:
                    kwargs.setdefault("device_mesh", self._topology.dp_cp_mesh)
                else:
                    kwargs.setdefault("process_group", self._topology.dp_cp_group)
            elif cfg.parallel.dp.mode == "none":
                kwargs.setdefault("checkpoint_group", self._topology.dp_cp_group)
        return ExecutorFactory.create(
            cfg.parallel.dp.mode,
            grad_accum_steps=cfg.grad_accum_steps,
            **kwargs,
        )

    def _load_preloaded_state(self) -> PreloadedState:
        """Read what the checkpoint contributes; a stub point for tests."""
        return ResumeLoader(
            self.config,
            self._param_path,
            self._resume,
            self._topology,
            self._instantiate_model,
        ).load()

    def _create_context(
        self, state: PreloadedState, executor: BaseExecutor
    ) -> TrainContext:
        resume_path = None
        if state.checkpoint is not None and self._param_path is not None:
            resume_path = Path(self._param_path)
        return TrainContext(
            world_size=get_world_size(),
            rank=get_rank(),
            topology=self._topology,
            config=self.config,
            model_config=state.model_config,
            pretrained_metadata=state.pretrained_metadata,
            executor=executor,
            epoch=state.epoch,
            consumed_samples=state.consumed_samples,
            epoch_sample_offset=state.epoch_sample_offset,
            optimizer_steps_completed=state.optimizer_steps_completed,
            checkpoint=state.checkpoint,
            metric_history=MetricHistory(resume_path),
            grad_snr_tracker=GradSNRTracker()
            if "grad_snr" in self.config.metrics
            else None,
            param_path=self._param_path,
        )

    def _prepare_model(
        self, context: TrainContext, executor: BaseExecutor, state: PreloadedState
    ) -> None:
        from astrai.parallel.runtime.parallelizer import load_sharded_state_dict

        cfg = self.config
        device = get_current_device()
        use_meta = (
            cfg.lora is None
            and get_world_size() > 1
            and (
                cfg.parallel.pp.size > 1
                or cfg.parallel.dp.mode == "fsdp"
                or cfg.parallel.tp.size > 1
            )
        )
        allowed_missing_ref: set[str] = set()

        def _load_or_init_sharded(sharded_model: nn.Module) -> None:
            if state.state_dict is None:
                sharded_model.apply(init_module_weights)
                return
            load_sharded_state_dict(
                sharded_model,
                state.state_dict,
                device=torch.device(device),
                strict=not allowed_missing_ref,
                allowed_missing=allowed_missing_ref,
            )

        def _before_shard(model: nn.Module) -> nn.Module:
            if not use_meta and cfg.parallel.pp.size == 1:
                model = model.to(device=device)
            if cfg.lora is not None:
                inject_lora(
                    model,
                    r=cfg.lora.r,
                    alpha=cfg.lora.alpha,
                    target_modules=set(cfg.lora.target_modules),
                )
            if state.state_dict is not None:
                allowed_missing = {
                    f"{name}.{parameter}" if name else parameter
                    for name, module in model.named_modules()
                    if isinstance(module, LoRALinear) and not self._resume
                    for parameter in ("lora_A", "lora_B")
                }
                allowed_missing_ref.update(allowed_missing)
                validate_model_state_dict(
                    model, state.state_dict, allowed_missing_keys=allowed_missing
                )
                if not use_meta:
                    result = model.load_state_dict(
                        state.state_dict, strict=not allowed_missing
                    )
                    missing = sorted(set(result.missing_keys) - allowed_missing)
                    if missing or result.unexpected_keys:
                        raise RuntimeError(
                            "Model state dict mismatch: "
                            f"missing={missing}, unexpected={result.unexpected_keys}"
                        )
                context.pretrained_metadata.update(
                    loaded_tensor_count=len(state.state_dict),
                    allowed_new_parameters=sorted(allowed_missing),
                )
            return model

        model, pp_boundaries = parallelize_model(
            lambda: self._instantiate_model(context.model_config),
            cfg,
            self._topology,
            executor,
            torch.device(device),
            use_meta=use_meta,
            before_shard=_before_shard,
            load_state_fn=_load_or_init_sharded,
        )
        executor.configure_execution(topology=self._topology, boundaries=pp_boundaries)
        if cfg.compile_mode is not None:
            logger.info("torch.compile enabled (mode=%s)", cfg.compile_mode)
            model = torch.compile(model, mode=cfg.compile_mode)

        optimizer = self._instantiate_optimizer(model)
        executor.validate_optimizer(optimizer)
        scheduler = self._instantiate_scheduler(optimizer, context.dataset_len)
        context.model, context.optimizer, context.scheduler = (
            model,
            optimizer,
            scheduler,
        )

    def _create_datasets(self, context: TrainContext) -> None:
        context.dataset, context.val_dataset = build_dataset_component(
            self.config.dataset, self.config.val_split, self.config.random_seed
        )

    def _create_dataloaders(
        self, context: TrainContext, train_dataset, val_dataset
    ) -> None:
        sampler_offset = context.epoch_sample_offset
        if self.config.rollout.mode == "async_round":
            sampler_offset //= context.dp_size
            extent = self._topology.samples_per_replica(len(train_dataset))
            if sampler_offset == extent:
                context.epoch += 1
                context.epoch_sample_offset = 0
                sampler_offset = 0
        context.dataloader = build_dataloader(
            train_dataset,
            self.config.dataset,
            self.config,
            self._topology,
            context.epoch,
            sampler_offset,
            training=True,
        )
        if val_dataset is not None:
            context.val_dataloader = build_dataloader(
                val_dataset,
                self.config.dataset,
                self.config,
                self._topology,
                0,
                0,
                shuffle=False,
            )
            context.on_shutdown(
                "val_loader", partial(stop_loader_workers, context.val_dataloader)
            )

    def _restore_optimizer_state(
        self, context: TrainContext, state: Optional[PreloadedState] = None
    ) -> None:
        """Hand every declared extra to its restorer; the table owns the order."""
        extras = (
            context.checkpoint.extra
            if context.checkpoint
            else (state.component_states if state is not None else {})
        )
        if not extras:
            return
        restore_extras(context, extras)
        logger.info("Restored %s from the checkpoint", ", ".join(sorted(extras)))

    def _create_strategy(self, context: TrainContext, executor: BaseExecutor) -> Dict:
        cfg = self.config
        cp_state = None
        if self._topology is not None and self._topology.cp_size > 1:
            self._validate_cp(context)
            cp_state = CPState(self._topology)
        kwargs = cfg._validate_strategy_kwargs(dict(cfg.strategy_kwargs))
        kwargs.setdefault("moe_aux_loss_coef", cfg.moe_aux_loss_coef)
        kwargs.setdefault(
            "gradient_chunked_logprobs", cfg.rollout.gradient_chunked_logprobs
        )
        capabilities = StrategyFactory.capabilities(cfg.strategy)
        if capabilities.online:
            kwargs["rollout_temperature"] = cfg.rollout.temperature
        if capabilities.reference_model:
            kwargs["ref_model"] = create_ref_model(
                lambda: self._instantiate_model(context.model_config),
                executor=executor,
                model=context.model,
                device=get_current_device(),
            )
        if capabilities.old_model:
            kwargs["old_model"] = (
                create_ref_model(
                    lambda: self._instantiate_model(context.model_config),
                    executor=executor,
                    model=context.model,
                    device=get_current_device(),
                )
                if capabilities.initialize_old_model
                else None
            )
        if capabilities.critic:
            critic, critic_optimizer = self._create_critic(context, executor)
            kwargs["critic"] = critic
            kwargs["critic_optimizer"] = critic_optimizer
            kwargs.setdefault("max_grad_norm", cfg.max_grad_norm)
        context.strategy = StrategyFactory.create(
            cfg.strategy,
            model=context.model,
            device=get_current_device(),
            executor=executor,
            **kwargs,
        )
        executor.configure_execution(
            topology=self._topology,
            schedule=build_step_schedule(
                executor,
                self._topology,
                batch_per_device=cfg.batch_per_device,
                grad_accum_steps=cfg.grad_accum_steps,
                cp=cp_state,
                sequence_parallel=cfg.parallel.tp.sequence_parallel,
                moe_aux_loss_coef=float(
                    kwargs.get("moe_aux_loss_coef", cfg.moe_aux_loss_coef)
                ),
            ),
        )
        self._restore_reference_model(context)
        return kwargs

    def _restore_reference_model(self, context: TrainContext) -> None:
        """Pin the resumed strategy's KL anchor to the checkpoint's reference.

        ``create_ref_model`` always rebuilds the reference from the
        *restored* actor, so without the persisted copy a resume would
        silently move the DPO/GRPO KL target — a different optimization
        objective after the restart.  Fresh runs keep the actor-derived
        reference (that *is* the intended anchor); warm starts via
        ``param_path`` without ``resume=True`` likewise.  The key and the
        missing-entry policy (fatal unless ``allow_reference_reanchor``) are
        declared in ``optional_extras.COMPONENT_EXTRAS``.
        """
        ref_model = getattr(context.strategy, "ref_model", None)
        if ref_model is None:
            return
        if not self._resume or context.checkpoint is None:
            return
        load_component_extra(
            context.checkpoint.extra, "reference_model", ref_model, self.config
        )

    def _validate_cp(self, context: TrainContext) -> None:
        """Guard the context-parallel support surface at build time."""
        cfg = self.config
        strategy_cls = StrategyFactory.get_component_class(cfg.strategy)
        if strategy_cls.loss_reduction is not LossReduction.TOKEN_MEAN:
            online = StrategyFactory.capabilities(cfg.strategy).online
            reason = (
                "rollouts run on the single-GPU inference scheduler, which "
                "has no context-parallel path"
                if online
                else "the logprob shift crosses shard boundaries and the "
                "per-sequence reductions need cp-group all-reduces"
            )
            raise ValueError(
                f"cp_size > 1 supports token-mean strategies (seq, sft) only; "
                f"'{cfg.strategy}' additionally needs: {reason}"
            )
        if cfg.parallel.dp.mode not in ("ddp", "fsdp"):
            raise ValueError(
                "cp_size > 1 requires --dp_mode ddp or fsdp: unsynced "
                "cp peers hold gradients of different sequence slices"
            )
        if (
            str(
                (context.model_config.get("backbone") or context.model_config).get(
                    "ffn_type", "mlp"
                )
            )
            == "moe"
        ):
            raise NotImplementedError(
                "cp_size > 1 does not support MoE yet: the load-balance aux "
                "loss would be computed per sequence slice instead of per token"
            )

    def _create_critic(
        self, context: TrainContext, executor: BaseExecutor
    ) -> Tuple[nn.Module, Optimizer]:
        """Build the PPO critic and its optimizer, restoring persisted state.

        The critic backbone warm-starts from the policy weights (standard
        actor-critic initialization; the fresh value head is the only
        randomly-initialized part).  On resume, the ``value_model`` /
        ``value_optimizer`` checkpoint extras override the warm start —
        and their absence is fatal rather than a silent fresh critic.  Both
        keys, and that fatal policy, are declared in
        ``optional_extras.COMPONENT_EXTRAS``.
        """
        cfg = self.config
        device = get_current_device()
        checkpoint = context.checkpoint
        critic_keys = component_extra_keys("critic", "critic_optimizer")
        if checkpoint is not None:
            require_component_extras(
                checkpoint.extra,
                critic_keys,
                strategy=cfg.strategy,
                requirement="critic state",
            )

        state_dict = executor.model_state_dict(context.model)
        if executor.use_distributed:
            state_dict = broadcast_state_dict(state_dict)
        critic = self.runtime.critic_model_fn()
        if state_dict is not None:
            state_dict = strip_compile_prefix(state_dict)
            result = critic.load_state_dict(state_dict, strict=False)
            if result.unexpected_keys:
                raise ValueError(
                    "critic model received unexpected keys from the policy "
                    f"state dict: {result.unexpected_keys[:3]}"
                )
            unexpected_missing = [
                key for key in result.missing_keys if not key.startswith("value_head.")
            ]
            if unexpected_missing:
                raise ValueError(
                    "critic backbone is missing policy parameters: "
                    f"{unexpected_missing[:3]}"
                )
        if checkpoint is not None:
            load_component_extra(checkpoint.extra, "value_model", critic, cfg)
        critic = critic.to(device)
        if cfg.precision.compute_dtype is not None:
            critic = critic.to(dtype=resolve_dtype(cfg.precision.compute_dtype))
        if cfg.precision.gradient_dtype != "model":
            gradient_dtype = resolve_dtype(cfg.precision.gradient_dtype)
            if any(
                p.requires_grad and p.dtype != gradient_dtype
                for p in critic.parameters()
            ):
                accumulator = MainGradientAccumulator(
                    critic, lambda: False, dtype=gradient_dtype
                )
                context.on_shutdown("critic_gradients", accumulator.close)
        if context.dp_size > 1 and dist.is_initialized():
            # The value head is freshly initialized on each rank. Start every
            # replica from rank zero's head before reducing its gradients.
            dp_group = context.topology.dp_group
            source = dist.get_global_rank(dp_group, 0) if dp_group is not None else 0
            for tensor in critic.state_dict().values():
                dist.broadcast(tensor, src=source, group=dp_group)
        critic.train()

        optimizer_factory = (
            self.runtime.critic_optimizer_fn or self._instantiate_optimizer
        )
        critic_optimizer = optimizer_factory(critic)
        if any(
            hasattr(p, "main_grad") for p in critic.parameters()
        ) and not supports_main_grad(critic_optimizer):
            raise TypeError("Critic optimizer must support main_grad")
        if checkpoint is not None:
            load_component_extra(
                checkpoint.extra, "value_optimizer", critic_optimizer, cfg
            )
        return critic, critic_optimizer

    def _configure_rollout(self, context: TrainContext, strategy_kwargs: Dict) -> None:
        configure_rollout(
            context=context,
            config=self.config,
            param_path=self._param_path,
            strategy_kwargs=strategy_kwargs,
            create_ref_model=create_ref_model,
            validate=self._validate_rollout_configuration,
            engine_core_cls=EngineLoop,
            tokenizer_cls=AutoTokenizer,
            reward_model_fn=self.runtime.reward_model_fn,
        )

    def _validate_rollout_configuration(self, executor: BaseExecutor) -> None:
        cfg = self.config
        if not StrategyFactory.capabilities(cfg.strategy).online:
            return
        if cfg.compile_mode is not None:
            raise ValueError(
                "Online rollout does not support torch.compile; set compile_mode=None"
            )
        capabilities = executor.rollout_capabilities()
        if not capabilities.supports_in_process:
            raise ValueError(capabilities.reason or "Online rollout is unsupported")
