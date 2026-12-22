"""Minimal, universal primitives isolating DTensor sharding details.

Every function accepts both plain ``torch.Tensor`` and 1D/2D+ ``DTensor``
operands transparently so upper layers (callbacks, metrics, optimizers,
checkpointing) never need to import or inspect ``DTensor`` directly.
"""

from typing import Any, Callable, Dict, Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch import nn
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


def _mesh_device(mesh) -> torch.device:
    if mesh.device_type == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    if mesh.device_type == "xpu":
        return torch.device("xpu", torch.xpu.current_device())
    return torch.device(mesh.device_type)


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
        if tensor.device.type != tensor.device_mesh.device_type and any(
            pl.is_shard() or pl.is_partial() for pl in tensor.placements
        ):
            mesh_dev = _mesh_device(tensor.device_mesh)
            tensor = wrap_like(tensor.to_local().detach().to(mesh_dev), tensor)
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


def _offloaded_dtensor_norm(grads: Sequence[DTensor]) -> torch.Tensor:
    """Global L2 norm for CPU-offloaded DTensors without staging gradients on GPU."""
    buckets: dict[tuple[int, tuple[int, ...]], tuple[object, list[torch.Tensor]]] = {}
    for g in grads:
        shard_dims = tuple(dim for dim, pl in enumerate(g.placements) if pl.is_shard())
        key = (id(g.device_mesh), shard_dims)
        entry = buckets.setdefault(key, (g.device_mesh, []))
        local = local_view(g)
        if local.numel() > 0:
            entry[1].append(local)
    total_sq = torch.zeros((), dtype=torch.float32)
    for (_, shard_dims), (mesh, locals_list) in buckets.items():
        sq = (
            sum(t.detach().float().square().sum() for t in locals_list)
            if locals_list
            else torch.zeros((), dtype=torch.float32)
        )
        if shard_dims:
            sq = sq.to(_mesh_device(mesh))
            for dim in shard_dims:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=mesh.get_group(dim))
            sq = sq.cpu()
        total_sq = total_sq + sq
    return total_sq.sqrt()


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
        # Group by (is_dtensor, is_offloaded, mesh_id) so heterogeneous plain +
        # DTensor, multi-mesh, or CPU-offloaded models reduce cleanly.
        groups: dict[tuple[bool, bool, int], list[torch.Tensor]] = {}
        for g in grads:
            is_dt = isinstance(g, DTensor)
            is_off = is_dt and g.device.type != g.device_mesh.device_type
            key = (is_dt, is_off, id(g.device_mesh) if is_dt else 0)
            groups.setdefault(key, []).append(g)
        norms = []
        for (_is_dt, is_off, _mesh_id), group in groups.items():
            if is_off:
                norms.append(_offloaded_dtensor_norm(group))
            else:
                norms.append(full_tensor(torch.nn.utils.get_total_norm(group)).float())
        if len(norms) == 1:
            total = norms[0]
        else:
            target_dev = norms[0].device
            total = torch.linalg.vector_norm(
                torch.stack([n.to(target_dev) for n in norms])
            )

    if (
        pp_group is not None
        and dist.is_initialized()
        and dist.get_world_size(pp_group) > 1
    ):
        orig_dev = total.device
        sq = total.float().square()
        if dist.get_backend(pp_group) == "nccl" and sq.device.type != "cuda":
            sq = sq.to(torch.device("cuda", torch.cuda.current_device()))
        dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=pp_group)
        total = sq.sqrt().to(orig_dev)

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


def transform_optimizer_state_dict(
    optimizer: Any,
    saved: Dict[str, Any],
    tensor_fn: Callable[
        [torch.Tensor, Optional[nn.Parameter], Optional[nn.Parameter]], torch.Tensor
    ],
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
    scalar_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Recursively transform state tensors in an optimizer or composite optimizer."""
    sub_optimizers = getattr(optimizer, "_sub_optimizers", None)
    if sub_optimizers is not None:
        return {
            name: (
                transform_optimizer_state_dict(
                    sub,
                    saved[name],
                    tensor_fn,
                    templates=templates,
                    scalar_fn=scalar_fn,
                )
                if sub is not None and saved.get(name) is not None
                else saved.get(name)
            )
            for name, sub in sub_optimizers.items()
        }

    params_by_idx = {
        idx: param
        for saved_g, live_g in zip(saved["param_groups"], optimizer.param_groups)
        for idx, param in zip(saved_g["params"], live_g["params"])
    }
    new_state: Dict[int, Dict[str, Any]] = {}
    for idx, state in saved["state"].items():
        param = params_by_idx.get(idx)
        tmpl = (
            templates.get(param)
            if (templates is not None and param is not None)
            else param
        )
        entry: Dict[str, Any] = {}
        for name, value in state.items():
            if not isinstance(value, torch.Tensor):
                entry[name] = value
            elif value.ndim > 0 and name != "step":
                entry[name] = tensor_fn(value, param, tmpl)
            elif scalar_fn is not None:
                entry[name] = scalar_fn(value)
            else:
                entry[name] = value
        new_state[idx] = entry
    return {**saved, "state": new_state}


def gather_optimizer_state_dict(
    optimizer: Any,
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
) -> Dict[str, Any]:
    """Collectively stream-gather an optimizer's state_dict to logical full CPU tensors."""
    return transform_optimizer_state_dict(
        optimizer,
        optimizer.state_dict(),
        lambda v, _p, tmpl: full_tensor(v, device="cpu", copy=True, template=tmpl),
        templates=templates,
        scalar_fn=lambda v: v.detach().to(device="cpu", copy=True),
    )


def slice_optimizer_state_dict(
    optimizer: Any,
    saved: Dict[str, Any],
    *,
    templates: Optional[Dict[nn.Parameter, nn.Parameter]] = None,
    target_device: Optional[torch.device] = None,
    pin_memory: bool = False,
    wrap_dtensor: bool = True,
) -> Dict[str, Any]:
    """Slice logical full CPU tensors in *saved* to match *optimizer*'s local shards."""
    return transform_optimizer_state_dict(
        optimizer,
        saved,
        lambda v, p, tmpl: slice_into_local(
            v,
            tmpl,
            device=target_device
            if target_device is not None
            else (local_view(p).device if p is not None else v.device),
            dtype=v.dtype,
            pin_memory=pin_memory or (p is not None and local_view(p).is_pinned()),
            wrap=wrap_dtensor,
        ),
        templates=templates,
    )


__all__ = [
    "full_tensor",
    "gather_optimizer_state_dict",
    "global_grad_norm",
    "local_view",
    "slice_into_local",
    "slice_optimizer_state_dict",
    "transform_optimizer_state_dict",
    "wrap_like",
]
