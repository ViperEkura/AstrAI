"""FSDP executor on the per-module ``fully_shard`` API."""

import logging
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import (
    FSDPModule,
    fully_shard,
)
from torch.distributed.tensor import DTensor

from astrai.parallel.executor.base import (
    _COMPILE_PREFIX,
    BaseExecutor,
    ExecutorFactory,
    RolloutCapabilities,
)
from astrai.parallel.tp import (
    gather_tp_state_dict,
    tp_process_group,
    tp_sharded_parameter_groups,
)

logger = logging.getLogger(__name__)


@ExecutorFactory.register("fsdp")
class FSDPExecutor(BaseExecutor):
    """FSDP executor using `torch.distributed.fsdp.fully_shard` (per-module API).

    Wraps decoder layers before their parent to overlap parameter gathers
    with compute. Set ``layerwise=False`` to retain coarse child wrapping
    when minimizing FSDP overhead matters more (for example, short sequences).
    Accumulation keeps full parameters between microbatches to avoid
    repeated all-gathers; disable this if memory is constrained.
    Skips the root model because ``ABC + Generic[T]`` in the MRO makes
    ``fully_shard``'s dynamic ``__class__`` assignment fail at the CPython level.
    Original ``Parameter`` objects are preserved (as DTensors) — no
    ``FlatParameter``, no ``use_orig_params=True`` hack.
    """

    def __init__(
        self,
        grad_accum_steps: int = 1,
        mesh: Optional[Any] = None,
        mp_policy: Optional[Any] = None,
        reshard_after_forward: bool = False,
        layerwise: bool = True,
        keep_unsharded_during_accumulation: bool = True,
    ):
        super().__init__(grad_accum_steps=grad_accum_steps)
        if not isinstance(layerwise, bool):
            raise ValueError("layerwise must be a boolean")
        if not isinstance(keep_unsharded_during_accumulation, bool):
            raise ValueError("keep_unsharded_during_accumulation must be a boolean")
        self._mesh = mesh
        self._mp_policy = mp_policy
        self._reshard_after_forward = reshard_after_forward
        self._layerwise = layerwise
        self._keep_unsharded_during_accumulation = keep_unsharded_during_accumulation

    def _prepare_model(self, model: nn.Module) -> nn.Module:
        if not self.use_distributed:
            logger.warning("FSDP backend selected but world_size=1, model not wrapped")
            return model

        kwargs = dict(
            mesh=self._mesh,
            mp_policy=self._mp_policy,
            reshard_after_forward=self._reshard_after_forward,
        )
        kwargs = {k: v for k, v in kwargs.items() if v is not None}

        layer_count = 0
        for child in model.children():
            if self._layerwise:
                layers = getattr(child, "layers", None)
                if isinstance(layers, nn.ModuleList):
                    for layer in layers:
                        fully_shard(layer, **kwargs)
                        layer_count += 1
            if isinstance(child, nn.ModuleList):
                for sub in child:
                    fully_shard(sub, **kwargs)
            else:
                fully_shard(child, **kwargs)

        logger.info(
            "FSDP wrapping applied to %d layers and %d direct children",
            layer_count,
            len(list(model.children())),
        )
        return model

    def rollout_capabilities(self):
        if self.use_distributed:
            return RolloutCapabilities(
                supports_in_process=False,
                reason=(
                    "Distributed FSDP online rollout is not supported: inference "
                    "requires a replicated model view, but parameters are sharded"
                ),
            )
        return super().rollout_capabilities()

    @contextmanager
    def _no_sync(self, model: nn.Module):
        fsdp_modules = [m for m in model.modules() if isinstance(m, FSDPModule)]
        if not fsdp_modules:
            yield
            return
        for module in fsdp_modules:
            if self._keep_unsharded_during_accumulation:
                module.set_reshard_after_backward(False, recurse=False)
            module.set_requires_gradient_sync(False, recurse=False)
        try:
            yield
        finally:
            for module in fsdp_modules:
                module.set_requires_gradient_sync(True, recurse=False)
                if self._keep_unsharded_during_accumulation:
                    module.set_reshard_after_backward(True, recurse=False)

    def clip_grad_norm(self, model: nn.Module, max_norm: float) -> float:
        if not self.use_distributed:
            return super().clip_grad_norm(model, max_norm)

        tp_groups = tp_sharded_parameter_groups(model) if dist.is_initialized() else {}
        if not tp_groups:
            # FSDP params are DTensors (sharded across ranks), and
            # get_total_norm reduces them to a globally-reduced replicated
            # DTensor — no extra all-reduce is needed. Manually summing the
            # local slice again would inflate the norm by sqrt(world_size)
            # and over-clip every step.
            total_norm = torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters() if p.grad is not None],
            )
            if isinstance(total_norm, DTensor):
                total_norm = total_norm.full_tensor()
        else:
            params = list(model.parameters())
            device = next((p.device for p in params if p.grad is not None), None)
            if device is None:
                device = params[0].device if params else torch.device("cpu")
            replicated_grads = []
            unique_groups = []
            sharded_by_group = {}
            for group in tp_groups.values():
                if group not in sharded_by_group:
                    sharded_by_group[group] = []
                    unique_groups.append(group)
            for p in params:
                if p.grad is None:
                    continue
                group = tp_groups.get(id(p))
                if group is None:
                    replicated_grads.append(p.grad)
                else:
                    sharded_by_group[group].append(p.grad)

            def _subset_sq_norm(grads):
                if not grads:
                    return torch.zeros((), dtype=torch.float32, device=device)
                norm = torch.nn.utils.get_total_norm(grads)
                if isinstance(norm, DTensor):
                    norm = norm.full_tensor()
                return norm.to(torch.float32).square()

            sq_total = _subset_sq_norm(replicated_grads)
            for group in unique_groups:
                local_sq = _subset_sq_norm(sharded_by_group[group])
                dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=group)
                sq_total = sq_total + local_sq
            total_norm = sq_total.sqrt()

        clip_coef = max_norm / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(clip_coef_clamped)

        return total_norm.item()

    def model_state_dict(self, model: nn.Module):
        if not self.use_distributed:
            return model.state_dict()

        tp_group = tp_process_group(model) if dist.is_initialized() else None
        keep_dp = (
            self.writes_checkpoints
            if tp_group is None
            else (self._mesh is None or self._mesh.get_local_rank() == 0)
        )

        # unshard() and full_tensor() are collective ops — all ranks must
        # participate. Non-owner ranks still call them but discard results.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.unshard()

        state_dict = model.state_dict()
        result = {}
        for k, v in state_dict.items():
            k = k.removeprefix(_COMPILE_PREFIX)
            if isinstance(v, DTensor):
                full = v.full_tensor()
                if keep_dp:
                    result[k] = full
            elif keep_dp:
                result[k] = v

        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

        if tp_group is not None and keep_dp:
            raw = getattr(model, "_orig_mod", model)
            result = gather_tp_state_dict(raw, result)

        if not self.writes_checkpoints or (
            tp_group is not None and dist.get_rank(tp_group) != 0
        ):
            return None

        return result
