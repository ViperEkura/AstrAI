"""Minimal, universal primitives isolating DTensor sharding details.

Every function accepts both plain ``torch.Tensor`` and 1D/2D+ ``DTensor``
operands transparently so upper layers (callbacks, metrics, optimizers,
checkpointing) never need to import or inspect ``DTensor`` directly.
"""

from typing import Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset


def local_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard of a ``DTensor``, or *tensor* unchanged if plain."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def wrap_like(local: torch.Tensor, template: Optional[torch.Tensor]) -> torch.Tensor:
    """Wrap *local* with *template*'s ``DTensor`` mesh/placements when sharded."""
    if not isinstance(template, DTensor):
        return local
    return DTensor.from_local(
        local_view(local),
        template.device_mesh,
        template.placements,
        shape=template.shape,
        stride=template.stride(),
        run_check=False,
    )


def full_tensor(
    tensor: torch.Tensor,
    *,
    device: Optional[Union[torch.device, str]] = None,
    copy: bool = False,
    template: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Materialize a logical full tensor (one tensor at a time, avoiding GPU OOM)."""
    if (
        not isinstance(tensor, DTensor)
        and isinstance(template, DTensor)
        and tensor.ndim > 0
    ):
        local_on_dev = tensor.detach().to(device=template.to_local().device, copy=False)
        tensor = wrap_like(local_on_dev, template)
    if isinstance(tensor, DTensor):
        gathered = tensor.full_tensor()
        if device is not None or copy:
            out = gathered.detach().to(
                device=device if device is not None else gathered.device,
                copy=True,
            )
            del gathered
            return out
        return gathered
    if device is not None or copy:
        return tensor.detach().to(
            device=device if device is not None else tensor.device,
            copy=copy,
        )
    return tensor


def slice_into_local(
    full: torch.Tensor,
    template: Optional[torch.Tensor],
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    pin_memory: bool = False,
    wrap: bool = False,
) -> torch.Tensor:
    """Slice a logical full tensor to match *template*'s local shard layout."""
    target_device = (
        device
        if device is not None
        else (local_view(template).device if template is not None else full.device)
    )
    target_dtype = dtype if dtype is not None else full.dtype
    if isinstance(template, DTensor):
        local_shape, global_offset = compute_local_shape_and_global_offset(
            template.shape, template.device_mesh, template.placements
        )
        slices = tuple(
            slice(offset, offset + length)
            for offset, length in zip(global_offset, local_shape)
        )
        local = full[slices].to(device=target_device, dtype=target_dtype, copy=True)
    else:
        local = full.to(device=target_device, dtype=target_dtype, copy=True)
    if pin_memory and local.device.type == "cpu" and not local.is_pinned():
        local = local.pin_memory()
    if wrap and isinstance(template, DTensor):
        return wrap_like(local, template)
    return local


def global_grad_norm(
    grads: Sequence[torch.Tensor],
    *,
    max_norm: Optional[float] = None,
    pp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    """Compute (and optionally clip) the global L2 norm across plain/DTensor grads."""
    if not grads:
        return torch.tensor(0.0)

    has_dtensor = any(isinstance(g, DTensor) for g in grads)
    if not has_dtensor:
        if all(g.dtype == torch.float32 for g in grads):
            total = torch.nn.utils.get_total_norm(grads)
        else:
            total = torch.linalg.vector_norm(
                torch.stack(
                    [torch.linalg.vector_norm(g, dtype=torch.float32) for g in grads]
                )
            )
    else:
        # Group by (is_dtensor, mesh_id) so heterogeneous plain + DTensor or
        # multi-mesh models never mix Tensor/DTensor inside get_total_norm.
        groups: dict[tuple[bool, int], list[torch.Tensor]] = {}
        for g in grads:
            key = (
                isinstance(g, DTensor),
                id(g.device_mesh) if isinstance(g, DTensor) else 0,
            )
            groups.setdefault(key, []).append(g)
        norms = [
            full_tensor(torch.nn.utils.get_total_norm(group)).float()
            for group in groups.values()
        ]
        total = (
            norms[0]
            if len(norms) == 1
            else torch.linalg.vector_norm(torch.stack(norms))
        )

    if (
        pp_group is not None
        and dist.is_initialized()
        and dist.get_world_size(pp_group) > 1
    ):
        sq = total.float().square()
        dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=pp_group)
        total = sq.sqrt()

    if max_norm is not None:
        clip_coef = (max_norm / (total + 1e-6)).clamp(max=1.0)
        local_grads = [local_view(g) for g in grads if local_view(g).numel() > 0]
        if local_grads:
            devices = {g.device for g in local_grads}
            if len(devices) == 1:
                torch._foreach_mul_(
                    local_grads, clip_coef.to(device=local_grads[0].device)
                )
            else:
                for g in local_grads:
                    g.mul_(clip_coef.to(device=g.device))

    return total


__all__ = [
    "full_tensor",
    "global_grad_norm",
    "local_view",
    "slice_into_local",
    "wrap_like",
]
