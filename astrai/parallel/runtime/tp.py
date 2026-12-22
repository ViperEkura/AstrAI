"""Tensor parallelism via PyTorch DTensor and ``distribute_module``.

Replaces legacy ``module.forward`` monkey-patching and pseudo context-manager
sharding with explicit :func:`apply_tensor_parallel` built on PyTorch's native
:class:`~torch.distributed.tensor.parallel.ColwiseParallel` and
:class:`~torch.distributed.tensor.parallel.RowwiseParallel` styles.

Because AstrAI's :class:`~astrai.model.components.linear.Linear` subclasses
``nn.Module`` rather than ``nn.Linear`` (for FP8 and consistent-GEMM dispatch),
thin subclasses :class:`_LinearColwise` and :class:`_LinearRowwise` invoke
``distribute_module`` directly so weights become genuine ``DTensor`` shards
(``Shard(0)`` / ``Shard(1)``) compatible with FSDP2 and ``DeviceMesh["tp"]``.
"""

import fnmatch
import logging
from functools import partial
from typing import Dict, Optional

import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import (
    DTensor,
    Placement,
    Replicate,
    Shard,
    distribute_module,
)
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    PrepareModuleInput,
    PrepareModuleOutput,
    RowwiseParallel,
    SequenceParallel,
    parallelize_module,
)

from astrai.config.train_config import TPConfig
from astrai.model.components.embedding import Embedding
from astrai.model.components.linear import Linear

logger = logging.getLogger(__name__)

#: Default plan for the standard AutoRegressiveLM module layout: attention
#: projections split over heads, MLP over ffn channels.
DEFAULT_TP_PLAN: Dict[str, str] = {
    "*.attention.q_proj": "colwise",
    "*.attention.k_proj": "colwise",
    "*.attention.v_proj": "colwise",
    "*.attention.o_proj": "rowwise",
    "*.mlp.up": "colwise",
    "*.mlp.gate": "colwise",
    "*.mlp.down": "rowwise",
}

#: Optional projections present on some GQA variants (e.g. gated attention).
OPTIONAL_TP_PLAN: Dict[str, str] = {
    "*.attention.gate": "colwise",
}

_SPLIT_STYLES = ("colwise", "rowwise")


class _LinearColwise(ColwiseParallel):
    """ColwiseParallel that supports AstrAI's ``Linear(nn.Module)``."""

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        if not isinstance(module, (Linear, nn.Linear)):
            raise NotImplementedError(
                f"_LinearColwise supports Linear/nn.Linear, got {type(module).__name__}"
            )
        return distribute_module(
            module,
            device_mesh,
            self._partition_linear_fn,
            partial(
                self._prepare_input_fn,
                self.input_layouts,
                self.desired_input_layouts,
            ),
            partial(
                self._prepare_output_fn,
                self.output_layouts,
                self.use_local_output,
            ),
        )


class _LinearRowwise(RowwiseParallel):
    """RowwiseParallel that supports AstrAI's ``Linear(nn.Module)``."""

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        if not isinstance(module, (Linear, nn.Linear)):
            raise NotImplementedError(
                f"_LinearRowwise supports Linear/nn.Linear, got {type(module).__name__}"
            )
        self.desired_input_layouts = (Shard(-1),)
        return distribute_module(
            module,
            device_mesh,
            self._partition_linear_fn,
            partial(
                self._prepare_input_fn,
                self.input_layouts,
                self.desired_input_layouts,
            ),
            partial(
                self._prepare_output_fn,
                self.output_layouts,
                self.use_local_output,
            ),
        )


class _EmbeddingRowwise(RowwiseParallel):
    """RowwiseParallel supporting AstrAI's custom ``Embedding(nn.Module)``."""

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        if not isinstance(module, (Embedding, nn.Embedding)):
            raise NotImplementedError(
                f"_EmbeddingRowwise supports Embedding/nn.Embedding, got {type(module).__name__}"
            )
        return distribute_module(
            module,
            device_mesh,
            self._partition_embedding_fn,
            partial(
                self._prepare_input_fn,
                self.input_layouts,
                self.desired_input_layouts,
            ),
            partial(
                self._prepare_output_fn,
                self.output_layouts,
                self.use_local_output,
            ),
        )


def _is_residual_rmsnorm(name: str, module: nn.Module) -> bool:
    """Return True for residual-stream RMSNorms eligible for SequenceParallel.

    Attention-internal Q/K norms operate on head-sharded full-sequence tensors
    and must stay outside SequenceParallel.
    """
    if type(module).__name__ != "RMSNorm":
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("q_norm", "k_norm") or ".attention." in name:
        return False
    return True


def _rescale_attention_heads(
    model: nn.Module, resolved: Dict[str, str], tp_size: int
) -> None:
    """Divide head metadata on attention modules whose q_proj was colwise-sharded."""
    for name, module in model.named_modules():
        if not hasattr(module, "n_heads") or not hasattr(module, "q_proj"):
            continue
        if not any(
            fnmatch.fnmatch(f"{name}.q_proj", pattern)
            for pattern in resolved
            if resolved[pattern] == "colwise"
        ):
            continue
        n_heads = module.n_heads
        n_kv_heads = getattr(module, "n_kv_heads", n_heads)
        if n_heads % tp_size or n_kv_heads % tp_size:
            raise ValueError(
                f"attention '{name}' cannot shard heads by tp_size="
                f"{tp_size}: n_heads={n_heads}, n_kv_heads={n_kv_heads}; "
                f"kv-head replication is not supported"
            )
        module.n_heads = n_heads // tp_size
        module.n_kv_heads = n_kv_heads // tp_size
        if hasattr(module, "n_rep"):
            module.n_rep = module.n_heads // module.n_kv_heads


def apply_tensor_parallel(
    model: nn.Module,
    tp_mesh: DeviceMesh,
    config: Optional[TPConfig] = None,
    *,
    plan: Optional[Dict[str, str]] = None,
) -> nn.Module:
    """Shard matched ``Linear`` modules of *model* onto *tp_mesh* using DTensor.

    Mutation is permanent (parameters become ``DTensor`` shards); this is an
    explicit setup step rather than a scoped context manager.
    """
    tp_size = tp_mesh.size()
    if tp_size <= 1:
        return model

    cfg = config or TPConfig(size=tp_size)
    resolved = plan if plan is not None else DEFAULT_TP_PLAN
    optional = {} if plan is not None else OPTIONAL_TP_PLAN
    combined = {**resolved, **optional}
    bad_styles = {
        key: style for key, style in combined.items() if style not in _SPLIT_STYLES
    }
    if bad_styles:
        raise ValueError(
            f"tp plan split styles must be one of {_SPLIT_STYLES}, got {bad_styles}"
        )

    sp = cfg.sequence_parallel
    col_in: Placement = Shard(1) if sp else Replicate()
    row_out: Placement = Shard(1) if sp else Replicate()

    hits = {key: 0 for key in resolved}
    parallel_plan = {}
    for name, module in model.named_modules():
        if isinstance(module, (Linear, nn.Linear)):
            matched_pattern = next(
                (pattern for pattern in combined if fnmatch.fnmatch(name, pattern)),
                None,
            )
            if matched_pattern is None:
                continue
            if matched_pattern in hits:
                hits[matched_pattern] += 1
            style = combined[matched_pattern]
            if style == "colwise":
                parallel_plan[name] = _LinearColwise(input_layouts=col_in)
            else:
                parallel_plan[name] = _LinearRowwise(output_layouts=row_out)

    unmatched = [key for key, count in hits.items() if count == 0]
    if unmatched:
        available = [
            name
            for name, module in model.named_modules()
            if isinstance(module, (Linear, nn.Linear))
        ]
        raise ValueError(
            f"tp plan entries matched no module: {sorted(unmatched)}; "
            f"available Linear keys include {available[:8]}"
        )

    tied = bool(
        getattr(
            model,
            "tie_word_embeddings",
            getattr(getattr(model, "config", None), "lm", None)
            and model.config.lm.tie_word_embeddings,
        )
    )
    embed_module = getattr(getattr(model, "model", None), "embed_tokens", None)
    has_real_embed = isinstance(embed_module, (Embedding, nn.Embedding))
    has_lm_head = hasattr(model, "lm_head") and isinstance(
        getattr(model, "lm_head", None), (Linear, nn.Linear)
    )

    if sp:
        for name, module in model.named_modules():
            if _is_residual_rmsnorm(name, module):
                parallel_plan[name] = SequenceParallel()
        if has_real_embed and not (cfg.loss_parallel and tied):
            parallel_plan["model.embed_tokens"] = PrepareModuleOutput(
                output_layouts=Replicate(),
                desired_output_layouts=Shard(1),
                use_local_output=True,
            )

    if cfg.loss_parallel:
        if has_real_embed and tied:
            parallel_plan["model.embed_tokens"] = _EmbeddingRowwise(
                input_layouts=Replicate(),
                output_layouts=row_out,
                use_local_output=True,
            )
        if has_lm_head:
            parallel_plan["lm_head"] = _LinearColwise(
                input_layouts=col_in,
                output_layouts=Shard(-1),
                use_local_output=False,
            )
    elif sp and has_lm_head:
        parallel_plan["lm_head"] = PrepareModuleInput(
            input_layouts=(Shard(1),),
            desired_input_layouts=(Replicate(),),
            use_local_output=True,
        )

    # parallelize_module applies each style's distribute_module hook (broadcasting
    # from TP rank 0 and sharding into DTensors automatically).
    parallelize_module(model, tp_mesh, parallel_plan)
    _rescale_attention_heads(model, combined, tp_size)

    logger.info(
        "tensor parallelism (DTensor): sharded %d modules over tp_size=%d "
        "(sequence_parallel=%s, loss_parallel=%s)",
        len(parallel_plan),
        tp_size,
        sp,
        cfg.loss_parallel,
    )
    return model


def to_local_tensor(tensor):
    """Return the local shard of a DTensor, or the tensor itself if plain."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


__all__ = [
    "DEFAULT_TP_PLAN",
    "OPTIONAL_TP_PLAN",
    "apply_tensor_parallel",
    "to_local_tensor",
]
