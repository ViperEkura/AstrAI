"""Unified TorchTitan-style model parallelization pipeline.

Applies orthogonal transformations in one fixed order so inner transforms never
conflict with outer ones:

    meta init -> before_shard -> PP slice -> TP/SP -> AC (checkpoint_wrapper) -> DP/FSDP2 -> materialize
"""

import importlib
from contextlib import nullcontext
from typing import Any, Callable, List, Mapping, Optional, Tuple, Type

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    checkpoint_wrapper,
)

from astrai.config.train_config import ActivationCheckpointingConfig, TrainConfig
from astrai.model.components.decoder_block import DecoderBlock
from astrai.parallel.comm.topology import ParallelTopology
from astrai.parallel.runtime.engine import BaseExecutor
from astrai.parallel.runtime.pipe.stage import DecoderStage
from astrai.parallel.runtime.tp import apply_tensor_parallel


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


def _clean_param_key(name: str) -> str:
    return name.removeprefix("_orig_mod.").replace("._checkpoint_wrapped_module", "")


@torch.no_grad()
def load_sharded_state_dict(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    strict: bool = True,
    allowed_missing: Optional[set[str]] = None,
) -> None:
    """Stream CPU full tensors into local (possibly 2D+ DTensor) shards without GPU OOM.

    Slices each DTensor parameter on CPU via ``compute_local_shape_and_global_offset``
    before copying only the rank-local slice onto *device*. Works uniformly for
    plain tensors, 1D FSDP/TP DTensors, and multi-dimensional 4D DTensors.
    """
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    allowed = allowed_missing or set()
    tie_embed = bool(getattr(model, "tie_word_embeddings", False))
    is_last = bool(getattr(model, "is_last", False))
    seen_keys: set[str] = set()
    missing: list[str] = []

    for raw_name, param in model.named_parameters(remove_duplicate=False):
        key = _clean_param_key(raw_name)
        src = state_dict.get(key)
        if (
            src is None
            and tie_embed
            and is_last
            and key == "lm_head.weight"
            and "model.embed_tokens.weight" in state_dict
        ):
            src = state_dict["model.embed_tokens.weight"]
        if src is None:
            if key not in allowed:
                missing.append(key)
            continue
        seen_keys.add(key)
        if isinstance(param, DTensor):
            local_shape, global_offset = compute_local_shape_and_global_offset(
                param.shape, param.device_mesh, param.placements
            )
            slices = tuple(
                slice(offset, offset + length)
                for offset, length in zip(global_offset, local_shape)
            )
            local_src = src[slices].to(device=device, dtype=param.dtype, copy=False)
            local_dst = param.to_local()
            if local_dst.numel() > 0:
                local_dst.copy_(local_src)
        else:
            param.copy_(src.to(device=device, dtype=param.dtype, copy=False))

    for raw_name, buf in model.named_buffers():
        key = _clean_param_key(raw_name)
        src = state_dict.get(key)
        if src is None:
            continue
        seen_keys.add(key)
        if isinstance(buf, DTensor):
            local_shape, global_offset = compute_local_shape_and_global_offset(
                buf.shape, buf.device_mesh, buf.placements
            )
            slices = tuple(
                slice(offset, offset + length)
                for offset, length in zip(global_offset, local_shape)
            )
            local_src = src[slices].to(device=device, dtype=buf.dtype, copy=False)
            local_dst = buf.to_local()
            if local_dst.numel() > 0:
                local_dst.copy_(local_src)
        else:
            buf.copy_(src.to(device=device, dtype=buf.dtype, copy=False))

    if strict and missing:
        raise RuntimeError(
            f"Sharded model state dict mismatch: missing={sorted(missing)}"
        )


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
    """Build and parallelize *model* in the canonical TorchTitan order.

    When ``use_meta=True``, sharding (PP -> TP/SP -> AC -> DP/FSDP2) runs on
    meta tensors *before* ``to_empty(device)`` so each rank only ever allocates
    memory for its own 4D shard.
    """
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
        model = executor.wrap_model(model)
        model = model.to_empty(device=device)
        if load_state_fn is not None:
            load_state_fn(model)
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


def _backbone_config(model_config: Mapping[str, Any]) -> Mapping[str, Any]:
    return model_config.get("backbone") or model_config


def _has_unsupported_4d_attention(backbone: Mapping[str, Any]) -> Optional[str]:
    attention = backbone.get("attention")
    if isinstance(attention, Mapping):
        attn_type = str(attention.get("type", "gqa"))
        if attn_type in ("mla", "gdn"):
            return attn_type
        layer_types = attention.get("layer_types") or ()
        for kind in layer_types:
            if str(kind) in ("mla", "gdn"):
                return str(kind)
    return None


def validate_parallel_plan(
    config: TrainConfig,
    model_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validate that the requested 4D parallelism combination is supported."""
    p = config.parallel

    if p.dp.size > 1 and p.dp.mode == "none":
        raise ValueError("dp.size > 1 requires dp.mode to be 'ddp' or 'fsdp'")

    if config.optimizer.params.get("shard_state", False):
        raise ValueError(
            "optimizer.params.shard_state has been removed; use parallel.dp.mode='fsdp' "
            "for sharded parameters, gradients, and optimizer states"
        )

    if p.tp.size > 1:
        if config.lora is not None:
            raise NotImplementedError(
                "tp.size > 1 does not support LoRA yet: the LoRALinear "
                "wrapper bypasses the sharded Linear forward"
            )
        if model_config is not None:
            backbone = _backbone_config(model_config)
            if str(backbone.get("ffn_type", "mlp")) == "moe":
                raise NotImplementedError(
                    "tp.size > 1 does not support MoE yet: expert dispatch and "
                    "the per-token aux loss assume full-feature router inputs"
                )
            unsupported_attn = _has_unsupported_4d_attention(backbone)
            if unsupported_attn is not None:
                raise NotImplementedError(
                    f"tp.size > 1 currently supports standard Dense GQA backbones only; "
                    f"attention type {unsupported_attn!r} is not supported yet"
                )
            if backbone.get("vision") is not None:
                raise NotImplementedError(
                    "tp.size > 1 does not support multimodal vision towers yet"
                )
    else:
        if p.tp.sequence_parallel or p.tp.loss_parallel:
            raise ValueError(
                "tp.sequence_parallel and tp.loss_parallel require tp.size > 1"
            )

    if p.cp.size > 1 and model_config is not None:
        backbone = _backbone_config(model_config)
        unsupported_attn = _has_unsupported_4d_attention(backbone)
        if unsupported_attn is not None:
            raise NotImplementedError(
                f"cp.size > 1 currently supports standard Dense GQA backbones only; "
                f"attention type {unsupported_attn!r} is not supported yet"
            )
        if backbone.get("vision") is not None:
            raise NotImplementedError(
                "cp.size > 1 does not support multimodal vision towers yet"
            )

    if p.pp.size > 1:
        if config.strategy not in ("seq", "sft"):
            raise ValueError("pipeline training supports SEQ/SFT strategies")
        if config.compile_mode or "grad_snr" in config.metrics:
            raise ValueError(
                "pipeline training currently requires eager execution without grad_snr"
            )
