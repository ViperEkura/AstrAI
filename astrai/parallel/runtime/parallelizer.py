"""Unified TorchTitan-style model parallelization pipeline.

Applies orthogonal transformations in one fixed order so inner transforms never
conflict with outer ones:

    meta init -> before_shard -> PP slice -> TP/SP -> AC (checkpoint_wrapper) -> DP/FSDP2 -> materialize
"""

import importlib
from contextlib import nullcontext
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple, Type

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    checkpoint_wrapper,
)
from torch.distributed.tensor import DTensor, Replicate

from astrai.config.train_config import ActivationCheckpointingConfig, TrainConfig
from astrai.model.components.decoder_block import DecoderBlock
from astrai.model.transformer import init_module_weights
from astrai.parallel.comm.topology import ParallelTopology
from astrai.parallel.runtime.engine import BaseExecutor
from astrai.parallel.runtime.pipe.stage import DecoderStage
from astrai.parallel.runtime.tp import apply_tensor_parallel
from astrai.parallel.sharding import local_view, slice_into_local


def resolve_module_type(target: str) -> Type[nn.Module]:
    """Resolve a strict ``module:QualName`` string to an ``nn.Module`` subclass."""
    if ":" not in target:
        raise ValueError(
            f"activation_checkpointing.targets entries must use 'module:QualName' "
            f"format, got {target!r}"
        )
    mod_name, qualname = target.split(":", 1)
    obj = importlib.import_module(mod_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    if not isinstance(obj, type) or not issubclass(obj, nn.Module):
        raise TypeError(
            f"activation_checkpointing target {target!r} must be an nn.Module subclass"
        )
    return obj


def _wrap_children_matching(
    root: nn.Module,
    predicate: Callable[[nn.Module], bool],
    *,
    impl: CheckpointImpl,
) -> None:
    """Wrap matching submodules in place using PyTorch ``checkpoint_wrapper``."""
    for name, child in list(root.named_children()):
        if predicate(child):
            setattr(root, name, checkpoint_wrapper(child, checkpoint_impl=impl))
        else:
            _wrap_children_matching(child, predicate, impl=impl)


def apply_activation_checkpointing(
    module: nn.Module,
    config: ActivationCheckpointingConfig,
    *,
    stage_index: int = 0,
    is_pipeline: bool = False,
) -> nn.Module:
    """Wrap matched submodules with ``checkpoint_wrapper`` before DP/FSDP2 wrapping."""
    if config.mode == "none":
        return module
    impl = (
        CheckpointImpl.REENTRANT
        if config.use_reentrant
        else CheckpointImpl.NO_REENTRANT
    )
    if config.mode == "selective":
        target_types = tuple(resolve_module_type(t) for t in config.targets)
        _wrap_children_matching(
            module, lambda m: isinstance(m, target_types), impl=impl
        )
        return module

    # mode == "full": per_stage_layers in PP already wrapped leading blocks inside DecoderStage.
    if is_pipeline and config.per_stage_layers:
        return module

    counter = 0

    def _every_n(child: nn.Module) -> bool:
        nonlocal counter
        if isinstance(child, DecoderBlock):
            wrap = counter % config.every_n_layers == 0
            counter += 1
            return wrap
        return False

    _wrap_children_matching(module, _every_n, impl=impl)
    return module


def _broadcast_tensor(
    tensor: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    compute_device: torch.device,
) -> None:
    """Broadcast *tensor* in place from group rank 0, staging on GPU for NCCL."""
    if dist.get_world_size(group) <= 1 or tensor.numel() == 0:
        return
    if dist.get_backend(group) == "nccl" and tensor.device.type != "cuda":
        staged = tensor.to(device=compute_device, copy=True)
        dist.broadcast(staged, group=group, group_src=0)
        tensor.copy_(staged.cpu())
    else:
        dist.broadcast(tensor, group=group, group_src=0)


def _move_non_dtensor_buffers(model: nn.Module, device: torch.device) -> None:
    """Keep non-sharded runtime buffers (e.g. ``freqs_cis``) on compute *device*."""
    for module in model.modules():
        for name, buf in list(module._buffers.items()):
            if buf is None or isinstance(buf, DTensor) or buf.device == device:
                continue
            module._buffers[name] = buf.to(device=device)


def _clean_state_key(name: str) -> str:
    return name.replace("._checkpoint_wrapped_module", "").removeprefix(
        "_checkpoint_wrapped_module."
    )


def load_sharded_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    strict: bool = True,
    allowed_missing: Iterable[str] = (),
) -> None:
    """Load full-tensor *state_dict* into a plain or N-D sharded ``DTensor`` model."""
    allowed = set(allowed_missing)
    expected: Dict[str, torch.Tensor] = {}
    alias_keys: set[str] = set()
    seen_param_ids: set[int] = set()
    for name, param in model.named_parameters(remove_duplicate=False):
        clean = _clean_state_key(name)
        expected[clean] = param
        if id(param) in seen_param_ids:
            alias_keys.add(clean)
        else:
            seen_param_ids.add(id(param))
    state_keys = set(model.state_dict().keys())
    for name, buf in model.named_buffers():
        clean = _clean_state_key(name)
        if clean in state_keys:
            expected[clean] = buf

    missing = sorted(
        k
        for k in expected
        if k not in state_dict and k not in allowed and k not in alias_keys
    )
    unexpected = sorted(k for k in state_dict if k not in expected)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"Sharded state dict mismatch: missing={missing}, unexpected={unexpected}"
        )

    copied_ids: set[int] = set()
    with torch.no_grad():
        for name, target in expected.items():
            if name not in state_dict or id(target) in copied_ids:
                continue
            copied_ids.add(id(target))
            local_target = local_view(target)
            if local_target.numel() == 0:
                continue
            sliced = slice_into_local(
                state_dict[name],
                target,
                device=local_target.device,
                dtype=local_target.dtype,
            )
            local_target.copy_(sliced)


def init_sharded_weights(
    model: nn.Module,
    topology: Optional[ParallelTopology] = None,
    *,
    compute_device: Optional[torch.device] = None,
) -> None:
    """Initialize materialized (possibly sharded/offloaded) weights and sync replicas."""
    model.apply(init_module_weights)

    if not dist.is_initialized():
        return
    dev = compute_device
    if dev is None:
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    with torch.no_grad():
        seen: set[int] = set()
        for param in model.parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            local = local_view(param)
            if isinstance(param, DTensor):
                for dim, placement in enumerate(param.placements):
                    if isinstance(placement, Replicate):
                        _broadcast_tensor(
                            local, param.device_mesh.get_group(dim), compute_device=dev
                        )
            elif topology is not None:
                if topology.dp_cp_group is not None and topology.dp_cp_size > 1:
                    _broadcast_tensor(local, topology.dp_cp_group, compute_device=dev)
                if topology.tp_group is not None and topology.tp_size > 1:
                    _broadcast_tensor(local, topology.tp_group, compute_device=dev)

        # Keep tied embed_tokens (stage 0) and lm_head (last stage) identical across PP.
        if (
            topology is not None
            and topology.pp_size > 1
            and topology.pp_group is not None
            and isinstance(model, DecoderStage)
            and model.tie_word_embeddings
        ):
            tied = model.tied_embedding_param
            if tied is not None:
                local_tied = local_view(tied)
                stage_0_rank = dist.get_global_rank(topology.pp_group, 0)
                last_rank = dist.get_global_rank(
                    topology.pp_group, topology.pp_size - 1
                )
                use_cuda = (
                    dist.get_backend(topology.pp_group) == "nccl"
                    and local_tied.device.type != "cuda"
                )
                buf = (
                    local_tied.to(device=dev, copy=True)
                    if use_cuda
                    else local_tied.contiguous()
                )
                if model.is_first:
                    dist.send(buf, dst=last_rank, group=topology.pp_group)
                elif model.is_last:
                    dist.recv(buf, src=stage_0_rank, group=topology.pp_group)
                    local_tied.copy_(buf.to(device=local_tied.device))


def parallelize_model(
    model_fn: Callable[[], nn.Module],
    config: TrainConfig,
    topology: Optional[ParallelTopology],
    executor: BaseExecutor,
    device: torch.device,
    *,
    use_meta: bool = False,
    before_shard: Optional[Callable[[nn.Module], nn.Module]] = None,
    load_state_fn: Optional[Callable[[nn.Module], None]] = None,
) -> Tuple[nn.Module, Optional[List[int]]]:
    """Build and parallelize *model* in the canonical TorchTitan order."""
    with torch.device("meta") if use_meta else nullcontext():
        model = model_fn()

    if before_shard is not None:
        model = before_shard(model)

    pp_boundaries: Optional[List[int]] = None
    is_pp = topology is not None and topology.pp_size > 1
    if is_pp:
        depth = len(model.model.layers)
        cuts = config.parallel.pp.split_points or [
            i * depth // topology.pp_size for i in range(1, topology.pp_size)
        ]
        counts = (
            config.activation_checkpointing.per_stage_layers or [0] * topology.pp_size
        )
        pp_boundaries = [0, *cuts, depth]
        model = DecoderStage(
            model, pp_boundaries, topology.pp_rank, counts[topology.pp_rank]
        )

    if topology is not None and topology.tp_size > 1:
        model = apply_tensor_parallel(model, topology.tp_mesh, config.parallel.tp)

    model = apply_activation_checkpointing(
        model,
        config.activation_checkpointing,
        stage_index=topology.pp_rank if is_pp else 0,
        is_pipeline=is_pp,
    )

    if use_meta:
        # Shard on meta before allocating storage so each rank only materializes
        # its own 1/(PP * DP * TP) shard.
        if executor.use_distributed:
            model = executor.wrap_model(model)
        param_device = (
            torch.device("cpu")
            if (executor.use_distributed and config.parallel.dp.cpu_offload)
            else device
        )
        model = model.to_empty(device=param_device)
        if param_device != device:
            _move_non_dtensor_buffers(model, device)
        if load_state_fn is not None:
            load_state_fn(model)
        if not executor.use_distributed:
            model = executor.wrap_model(model)
        return model, pp_boundaries

    if is_pp:
        model = model.to(device)
    elif (
        next(model.parameters(), None) is not None
        and next(model.parameters()).device != device
    ):
        model = model.to(device)

    model = executor.wrap_model(model)
    return model, pp_boundaries


def validate_parallel_plan(
    config: TrainConfig,
    model_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validate that the requested parallelism combination is currently supported."""
    p = config.parallel

    if p.nprocs > 1 and p.dp.mode == "none":
        raise ValueError(
            "dp.mode='none' requires all parallel dimensions to be 1; "
            "set dp.mode to 'ddp' or 'fsdp' for distributed parallelism"
        )
    if p.dp.cpu_offload and p.dp.mode == "none":
        raise ValueError("dp.cpu_offload requires dp.mode='ddp' or 'fsdp'")

    if p.tp.size > 1:
        if p.cp.size > 1 and p.tp.sequence_parallel:
            raise NotImplementedError(
                "cp.size > 1 combined with tp.sequence_parallel=True is unsupported: "
                "sequence-sharded Shard(1) DTensors conflict with Ring-Attention SDPA"
            )
        if config.lora is not None:
            raise NotImplementedError(
                "tp.size > 1 does not support LoRA yet: the LoRALinear "
                "wrapper bypasses the sharded Linear forward"
            )
        if model_config is not None:
            backbone = model_config.get("backbone") or model_config
            if str(backbone.get("ffn_type", "mlp")) == "moe":
                raise NotImplementedError(
                    "tp.size > 1 does not support MoE yet: expert dispatch and "
                    "the per-token aux loss assume full-feature router inputs"
                )
    else:
        if p.tp.sequence_parallel or p.tp.loss_parallel:
            raise ValueError(
                "tp.sequence_parallel and tp.loss_parallel require tp.size > 1"
            )

    if p.pp.size > 1:
        if config.strategy not in ("seq", "sft", "dft"):
            raise ValueError("pipeline training supports SEQ/SFT/DFT strategies only")
        if config.compile_mode or "grad_snr" in config.metrics:
            raise ValueError(
                "pipeline training currently requires eager execution without grad_snr"
            )
        if p.tp.loss_parallel and model_config is not None:
            lm_cfg = model_config.get("lm") or {}
            tied = bool(
                lm_cfg.get(
                    "tie_word_embeddings",
                    model_config.get("tie_word_embeddings", False),
                )
            )
            if tied:
                raise NotImplementedError(
                    "pp.size > 1 with tie_word_embeddings=True does not support "
                    "tp.loss_parallel=True: stage-0 embed_tokens and last-stage "
                    "lm_head have asymmetric TP placements"
                )
