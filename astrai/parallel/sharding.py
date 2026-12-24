"""Minimal, universal primitives isolating DTensor sharding details.

Every function accepts both plain ``torch.Tensor`` and 1D/2D+ ``DTensor``
operands transparently so upper layers (callbacks, metrics, optimizers,
checkpointing) never need to import or inspect ``DTensor`` directly.
"""

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import Placement, Shard, _StridedShard


def is_shard_placement(placement: Placement) -> bool:
    """Return True for both ``Shard`` and FSDP2+TP's ``_StridedShard``."""
    return placement.is_shard() or isinstance(placement, _StridedShard)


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
            is_shard_placement(pl) or pl.is_partial() for pl in tensor.placements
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


def _local_sq_norm(
    tensors: Sequence[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """Fused FP32 sum of squared L2 norms for local tensors on *device*."""
    by_dtype: Dict[torch.dtype, List[torch.Tensor]] = {}
    for t in tensors:
        if t.numel() > 0:
            by_dtype.setdefault(t.dtype, []).append(t.detach())
    if not by_dtype:
        return torch.zeros((), dtype=torch.float32, device=device)
    parts: List[torch.Tensor] = []
    for group in by_dtype.values():
        norms = torch._foreach_norm(group, 2.0)
        parts.append(torch.stack([n.float() for n in norms]).square().sum())
    total = parts[0]
    for part in parts[1:]:
        total = total + part
    return total


def _dtensor_bucket_norm_sq(
    grads: Sequence[torch.Tensor], target_device: torch.device
) -> torch.Tensor:
    """Global squared L2 norm across plain and N-D sharded/offloaded DTensors."""
    buckets: Dict[
        Tuple[int, Tuple[int, ...], torch.device],
        Tuple[Optional[Any], List[torch.Tensor]],
    ] = {}
    partial_grads: List[DTensor] = []
    for g in grads:
        if isinstance(g, DTensor):
            if any(pl.is_partial() for pl in g.placements):
                partial_grads.append(g)
                continue
            shard_dims = tuple(
                dim for dim, pl in enumerate(g.placements) if is_shard_placement(pl)
            )
            local = local_view(g)
            key = (id(g.device_mesh), shard_dims, local.device)
            entry = buckets.setdefault(key, (g.device_mesh, []))
            entry[1].append(local)
        else:
            key = (0, (), g.device)
            entry = buckets.setdefault(key, (None, []))
            entry[1].append(g)

    total_sq = torch.zeros((), dtype=torch.float32, device=target_device)
    for (_mesh_id, shard_dims, local_dev), (mesh, locals_list) in buckets.items():
        sq = _local_sq_norm(locals_list, local_dev)
        if shard_dims and mesh is not None:
            mesh_dev = _mesh_device(mesh)
            if sq.device != mesh_dev:
                sq = sq.to(mesh_dev)
            for dim in shard_dims:
                dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=mesh.get_group(dim))
        total_sq = total_sq + sq.to(target_device)

    if partial_grads:
        for g in partial_grads:
            sq = full_tensor(torch.nn.utils.get_total_norm([g])).float().square()
            total_sq = total_sq + sq.to(target_device)

    return total_sq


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
        target_dev = local_view(grads[0]).device
        total = _dtensor_bucket_norm_sq(grads, target_dev).sqrt()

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


def is_sharded(tensor: torch.Tensor) -> bool:
    """Return True if *tensor* is a ``DTensor`` with any shard placement."""
    return isinstance(tensor, DTensor) and any(
        is_shard_placement(pl) for pl in tensor.placements
    )


def validate_sharded_2d(param: torch.Tensor, owner: str = "Matrix optimizer") -> None:
    """Verify *param* is a 2D logical matrix with valid N-D ``DTensor`` placements."""
    if param.ndim != 2:
        raise ValueError(
            f"{owner} only supports 2D matrices, got shape {tuple(param.shape)}"
        )
    if not isinstance(param, DTensor):
        return
    for placement in param.placements:
        if not (is_shard_placement(placement) or placement.is_replicate()):
            raise ValueError(
                f"{owner} supports only Shard(0), Shard(1), or Replicate placements, "
                f"got {placement!r}"
            )
        if is_shard_placement(placement) and placement.dim not in (0, 1):
            raise ValueError(
                f"{owner} supports only Shard(0) or Shard(1) for 2D matrices, "
                f"got {placement!r}"
            )


def _gather_chunk(
    chunk: List[Tuple[int, torch.Tensor, torch.Tensor]],
    *,
    extract: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    sample_param = chunk[0][1]
    sharded = is_sharded(sample_param)
    mesh = sample_param.device_mesh if isinstance(sample_param, DTensor) else None
    mesh_dev = _mesh_device(mesh) if mesh is not None else None

    locals_list = []
    for _, param, upd in chunk:
        tensor = extract(param, upd)
        if mesh_dev is not None and tensor.device.type != mesh_dev.type:
            tensor = tensor.detach().to(mesh_dev)
        locals_list.append(tensor)

    if sharded:
        wrapped = [wrap_like(t, p) for t, (_, p, _) in zip(locals_list, chunk)]
        packed = torch.stack(wrapped) if len(wrapped) > 1 else wrapped[0]
        return packed.full_tensor()
    return torch.stack(locals_list) if len(locals_list) > 1 else locals_list[0]


def _all_to_all_to_owner(
    wave: List[Tuple[int, torch.Tensor, torch.Tensor]],
    *,
    extract: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    world: int,
    shard_dim: int,
    full_shape: Tuple[int, int],
    mesh_dev: torch.device,
    group: dist.ProcessGroup,
) -> torch.Tensor:
    """Gather local shards of ``k * world`` matrices so each rank owns ``k`` full matrices."""
    k = len(wave) // world
    full_m, full_n = full_shape
    locals_list = []
    for _, param, upd in wave:
        tensor = extract(param, upd)
        if tensor.device.type != mesh_dev.type:
            tensor = tensor.detach().to(mesh_dev)
        locals_list.append(tensor)

    if shard_dim == 0:
        local_m = full_m // world
        send_buf = (
            torch.stack(locals_list, dim=0).view(world, k, local_m, full_n).contiguous()
        )
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        return recv_buf.transpose(0, 1).contiguous().view(k, full_m, full_n)

    local_n = full_n // world
    send_buf = (
        torch.stack(locals_list, dim=0).view(world, k, full_m, local_n).contiguous()
    )
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)
    return recv_buf.permute(1, 2, 0, 3).contiguous().view(k, full_m, full_n)


def _all_to_all_from_owner(
    owned_out: torch.Tensor,
    *,
    world: int,
    shard_dim: int,
    full_shape: Tuple[int, int],
    target_device: torch.device,
    group: dist.ProcessGroup,
) -> Tuple[torch.Tensor, ...]:
    """Scatter each rank's ``k`` computed full matrices back to every rank's local shards."""
    k = owned_out.shape[0]
    full_m, full_n = full_shape
    if shard_dim == 0:
        local_m = full_m // world
        send_buf = (
            owned_out.view(k, world, local_m, full_n).transpose(0, 1).contiguous()
        )
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        result = recv_buf.view(world * k, local_m, full_n)
    else:
        local_n = full_n // world
        send_buf = (
            owned_out.view(k, full_m, world, local_n).permute(2, 0, 1, 3).contiguous()
        )
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        result = recv_buf.view(world * k, full_m, local_n)

    if result.device != target_device:
        result = result.to(device=target_device)
    return result.unbind(0)


def _can_use_owner_wave(sample_param: torch.Tensor, bucket_len: int) -> bool:
    if (
        not isinstance(sample_param, DTensor)
        or not dist.is_initialized()
        or len(sample_param.placements) != 1
    ):
        return False
    placement = sample_param.placements[0]
    if not isinstance(placement, Shard) or placement.dim not in (0, 1):
        return False
    mesh = sample_param.device_mesh
    world = mesh.size(0)
    if world <= 1 or bucket_len < world:
        return False
    if sample_param.shape[placement.dim] % world != 0:
        return False
    return dist.get_backend(mesh.get_group(0)) == "nccl"


def map_full_2d(
    items: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    fn: Callable[..., torch.Tensor],
    *,
    batch_size: int = 1,
    include_param: bool = False,
) -> List[torch.Tensor]:
    """Run *fn* on logical full 2D matrices and slice results back to local shards.

    Each entry in *items* is ``(param, local_update)``. Matrices with identical
    logical shape, dtype, device, mesh, and placements are bucketed into chunks
    of up to *batch_size* so sharded gathers and batched kernels share a single
    collective/launch. For 1D NCCL-sharded matrices (e.g. FSDP2), full waves of
    ``k * world`` matrices use owner-rank ``all_to_all_single`` dispatch so each
    rank computes only ``1 / world`` of the matrices in parallel. Non-sharded
    tensors incur zero communication; CPU-offloaded CUDA-mesh DTensors run *fn*
    on the mesh accelerator and slice results back to each parameter's local
    device.
    """
    if not items:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    buckets: Dict[Tuple[Any, ...], List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}
    for idx, (param, local_upd) in enumerate(items):
        local_p = local_view(param)
        is_dt = isinstance(param, DTensor)
        key = (
            tuple(param.shape),
            local_p.device,
            local_upd.dtype,
            param.dtype,
            id(param.device_mesh) if is_dt else 0,
            tuple(param.placements) if is_dt else (),
        )
        buckets.setdefault(key, []).append((idx, param, local_upd))

    outputs: List[Optional[torch.Tensor]] = [None] * len(items)
    for bucket in buckets.values():
        start = 0
        sample_param = bucket[0][1]
        if _can_use_owner_wave(sample_param, len(bucket)):
            assert isinstance(sample_param, DTensor)
            mesh = sample_param.device_mesh
            world = mesh.size(0)
            group = mesh.get_group(0)
            shard_dim = sample_param.placements[0].dim  # type: ignore[union-attr]
            mesh_dev = _mesh_device(mesh)
            full_shape = (int(sample_param.shape[0]), int(sample_param.shape[1]))
            target_dev = local_view(sample_param).device

            while len(bucket) - start >= world:
                k = min(batch_size, (len(bucket) - start) // world)
                wave = bucket[start : start + k * world]
                owned_upd = _all_to_all_to_owner(
                    wave,
                    extract=lambda _p, u: u,
                    world=world,
                    shard_dim=shard_dim,
                    full_shape=full_shape,
                    mesh_dev=mesh_dev,
                    group=group,
                )
                upd_arg = owned_upd if k > 1 else owned_upd[0]
                if include_param:
                    owned_param = _all_to_all_to_owner(
                        wave,
                        extract=lambda p, _u: local_view(p),
                        world=world,
                        shard_dim=shard_dim,
                        full_shape=full_shape,
                        mesh_dev=mesh_dev,
                        group=group,
                    )
                    param_arg = owned_param if k > 1 else owned_param[0]
                    owned_out = fn(upd_arg, param_arg)
                else:
                    owned_out = fn(upd_arg)
                owned_out_3d = owned_out if k > 1 else owned_out.unsqueeze(0)
                local_parts = _all_to_all_from_owner(
                    owned_out_3d,
                    world=world,
                    shard_dim=shard_dim,
                    full_shape=full_shape,
                    target_device=target_dev,
                    group=group,
                )
                for (orig_idx, _, _), local_dir in zip(wave, local_parts):
                    outputs[orig_idx] = local_dir
                start += k * world

        for pos in range(start, len(bucket), batch_size):
            chunk = bucket[pos : pos + batch_size]
            full_upd = _gather_chunk(chunk, extract=lambda _p, u: u)
            if include_param:
                full_param = _gather_chunk(chunk, extract=lambda p, _u: local_view(p))
                full_out = fn(full_upd, full_param)
            else:
                full_out = fn(full_upd)

            parts: Iterable[torch.Tensor] = (
                full_out.unbind(0) if len(chunk) > 1 else (full_out,)
            )
            for (orig_idx, param, _), full_dir in zip(chunk, parts):
                local_p = local_view(param)
                if is_sharded(param):
                    outputs[orig_idx] = slice_into_local(
                        full_dir, param, device=local_p.device
                    )
                else:
                    outputs[orig_idx] = full_dir.to(device=local_p.device)

    return outputs  # type: ignore[return-value]


__all__ = [
    "full_tensor",
    "gather_optimizer_state_dict",
    "global_grad_norm",
    "is_shard_placement",
    "is_sharded",
    "local_view",
    "map_full_2d",
    "slice_into_local",
    "slice_optimizer_state_dict",
    "transform_optimizer_state_dict",
    "validate_sharded_2d",
    "wrap_like",
]
