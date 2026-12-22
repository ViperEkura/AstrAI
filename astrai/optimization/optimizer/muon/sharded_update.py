"""Muon updates for local and multi-dimensional sharded matrix parameters."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch import Tensor, optim
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.optim._muon import (
    _adjust_lr,
    _zeropower_via_newtonschulz,
)

from astrai.extension.newton_schulz import newton_schulz

MatrixTriple = Tuple[Tensor, Tensor, Tensor]


def _resolve_backend(use_ns_kernels: bool, ns_backend: Optional[str]) -> str:
    if ns_backend is None:
        return "auto" if use_ns_kernels else "torch"
    if ns_backend == "cuda":
        return "auto"
    if ns_backend not in ("torch", "auto"):
        raise ValueError("ns_backend must be torch, cuda or auto")
    return ns_backend


def _batched_sharded_matrices(
    triples: List[MatrixTriple], batch_size: int
) -> Iterator[List[MatrixTriple]]:
    buckets: Dict[Tuple[Any, ...], List[MatrixTriple]] = {}
    for param, grad, buf in triples:
        key = (
            tuple(grad.shape),
            grad.device,
            grad.dtype,
            buf.dtype,
            param.dtype,
            id(grad.device_mesh),
            tuple(grad.placements),
        )
        buckets.setdefault(key, []).append((param, grad, buf))
    for bucket in buckets.values():
        for start in range(0, len(bucket), batch_size):
            yield bucket[start : start + batch_size]


def _single_tensor_muon_preserving_momentum(
    params: List[Tensor],
    grads: List[Tensor],
    bufs: List[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: Tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: Optional[str],
    has_complex: bool,
) -> None:
    """Single-tensor Muon step that never mutates a bf16 momentum buffer in place.

    PyTorch 2.13's ``_zeropower_via_newtonschulz`` normalizes a bf16 input in
    place (``grad.bfloat16().div_(...)``). Without Nesterov the update *is* the
    momentum buffer, so cloning before orthogonalization preserves the raw EMA
    momentum across PyTorch 2.13 and newer releases alike.
    """
    if has_complex:
        raise ValueError("Complex parameters are not supported")
    lr = lr.item() if isinstance(lr, Tensor) else lr
    for param, grad, buf in zip(params, grads, bufs):
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")
        buf.lerp_(grad, 1 - momentum)
        if nesterov:
            update = grad.lerp(buf, momentum)
        elif buf.dtype == torch.bfloat16:
            update = buf.clone()
        else:
            update = buf
        update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


def _single_tensor_muon_reuse_buffers(
    params: List[Tensor],
    grads: List[Tensor],
    bufs: List[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: Tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: Optional[str],
    has_complex: bool,
    backend: str = "torch",
    batch_ns_updates: bool = False,
    ns_batch_size: int = 4,
) -> None:
    """Apply local Muon updates with reusable buffers and optional batching."""
    if has_complex:
        raise ValueError("Complex parameters are not supported")
    lr = lr.item() if isinstance(lr, Tensor) else lr
    buckets: Dict[Tuple[Any, ...], List[MatrixTriple]] = {}
    for param, grad, buf in zip(params, grads, bufs):
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")
        key = (tuple(grad.shape), grad.device, grad.dtype, buf.dtype, param.dtype)
        buckets.setdefault(key, []).append((param, grad, buf))
    batch_size = ns_batch_size if batch_ns_updates else 1
    for bucket in buckets.values():
        for start in range(0, len(bucket), batch_size):
            chunk = bucket[start : start + batch_size]
            updates = []
            for _, grad, buf in chunk:
                buf.lerp_(grad, 1 - momentum)
                updates.append(grad.lerp(buf, momentum) if nesterov else buf)
            if len(chunk) > 1:
                packed = torch.stack(updates)
            elif not nesterov and updates[0].dtype == torch.bfloat16:
                # ``newton_schulz`` normalizes a bf16 matrix in place. Without a
                # Nesterov blend the update *is* the momentum buffer, so it gets
                # a copy: torch's step leaves the raw momentum in the state.
                packed = updates[0].clone()
            else:
                packed = updates[0]
            output = newton_schulz(
                packed, ns_coefficients, ns_steps, eps, backend=backend
            )
            for index, (param, _, _) in enumerate(chunk):
                update = output[index] if len(chunk) > 1 else output
                adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
                param.mul_(1 - lr * weight_decay)
                param.add_(update, alpha=-adjusted_lr)


def _validate_sharded_matrix(param: DTensor) -> None:
    if param.ndim != 2:
        raise ValueError("sharded Muon requires a 2D logical matrix")
    if param.device_mesh.ndim < 1 or len(param.placements) != param.device_mesh.ndim:
        raise ValueError("sharded Muon requires placements matching device_mesh.ndim")
    for placement in param.placements:
        if not isinstance(placement, (Shard, Replicate)) or (
            isinstance(placement, Shard) and placement.dim not in (0, 1)
        ):
            raise ValueError(
                "sharded Muon supports only Shard(0), Shard(1) or Replicate placements"
            )


def _run_newton_schulz(
    full: Tensor,
    group: Mapping,
    backend: str,
    *,
    reuse_ns_buffers: bool = False,
) -> Tensor:
    coefficients = group["ns_coefficients"]
    steps = group["ns_steps"]
    eps = group["eps"]
    if backend == "auto" or reuse_ns_buffers:
        return newton_schulz(full, coefficients, steps, eps, backend=backend)
    if full.ndim == 2:
        return _zeropower_via_newtonschulz(full, coefficients, steps, eps)
    return torch.stack(
        [
            _zeropower_via_newtonschulz(item, coefficients, steps, eps)
            for item in full.unbind(0)
        ]
    )


def _flat_mesh_group(mesh) -> Tuple[Optional[dist.ProcessGroup], int, int]:
    """Return ``(group, local_rank, group_size)`` spanning all dims of *mesh*."""
    if mesh.ndim == 1:
        size = mesh.size()
        if size <= 1:
            return None, 0, 1
        return mesh.get_group(), mesh.get_local_rank(), size
    flat_mesh = mesh._flatten()
    size = flat_mesh.size()
    if size <= 1:
        return None, 0, 1
    return flat_mesh.get_group(), flat_mesh.get_local_rank(), size


def _apply_ortho_to_chunk(
    chunk: List[MatrixTriple],
    ortho: Tensor,
    lr: float,
    weight_decay: float,
    adjust_lr_fn: Optional[str],
) -> None:
    """Slice global orthogonalized matrix(es) back into each rank's local DTensor shard."""
    matrices = ortho.unbind(0) if len(chunk) > 1 else (ortho,)
    for (param, _, _), full_update in zip(chunk, matrices):
        local_param = param.to_local()
        if local_param.numel() == 0:
            continue
        local_shape, global_offset = compute_local_shape_and_global_offset(
            param.shape, param.device_mesh, param.placements
        )
        slices = tuple(
            slice(offset, offset + length)
            for offset, length in zip(global_offset, local_shape)
        )
        local_update = full_update[slices].to(
            device=local_param.device, dtype=local_param.dtype
        )
        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
        local_param.mul_(1 - lr * weight_decay)
        local_param.add_(local_update, alpha=-adjusted_lr)


def step_sharded_muon(
    chunks: Iterable[List[MatrixTriple]],
    group: Mapping,
    backend: str,
    *,
    reuse_ns_buffers: bool = False,
) -> None:
    """Apply distributed owner-sharded Newton-Schulz updates to 1D/2D+ matrix DTensors.

    Matrices sharing a ``DeviceMesh`` are grouped into parallel rounds of up to
    ``mesh_world_size`` chunks. Within each round, each rank gathers and owns
    at most one chunk, runs Newton-Schulz concurrently across all ranks (scaling
    NS compute by ``1 / mesh_world_size``), and broadcasts orthogonalized results
    so every rank slices its local shard in place.
    """
    lr = group["lr"].item() if isinstance(group["lr"], Tensor) else group["lr"]
    weight_decay = group["weight_decay"]
    momentum = group["momentum"]
    nesterov = group["nesterov"]
    adjust_lr_fn = group["adjust_lr_fn"]

    # Group chunks by their DeviceMesh so each mesh executes owner-sharded rounds.
    by_mesh: Dict[int, Tuple[Any, List[List[MatrixTriple]]]] = {}
    for chunk in chunks:
        mesh = chunk[0][0].device_mesh
        by_mesh.setdefault(id(mesh), (mesh, []))[1].append(chunk)

    for mesh, mesh_chunks in by_mesh.values():
        flat_group, group_rank, group_size = _flat_mesh_group(mesh)
        if flat_group is None or group_size <= 1:
            for chunk in mesh_chunks:
                updates = []
                for _, grad, buf in chunk:
                    buf.lerp_(grad, 1 - momentum)
                    updates.append(grad.lerp(buf, momentum) if nesterov else buf)
                packed = torch.stack(updates) if len(updates) > 1 else updates[0]
                full = packed.full_tensor()
                if not nesterov and full.dtype == torch.bfloat16:
                    full = full.clone()
                ortho = _run_newton_schulz(
                    full, group, backend, reuse_ns_buffers=reuse_ns_buffers
                )
                _apply_ortho_to_chunk(chunk, ortho, lr, weight_decay, adjust_lr_fn)
            continue

        # Process chunks in parallel rounds of up to `group_size` owners.
        for round_start in range(0, len(mesh_chunks), group_size):
            round_chunks = mesh_chunks[round_start : round_start + group_size]
            my_full: Optional[Tensor] = None
            chunk_specs: List[
                Tuple[List[MatrixTriple], Tuple[int, ...], torch.dtype, torch.device]
            ] = []

            # Step 1: Update local momentum and materialize full matrices only on owners.
            for owner, chunk in enumerate(round_chunks):
                updates = []
                for _, grad, buf in chunk:
                    buf.lerp_(grad, 1 - momentum)
                    updates.append(grad.lerp(buf, momentum) if nesterov else buf)
                packed = torch.stack(updates) if len(updates) > 1 else updates[0]
                full = packed.full_tensor()
                shape = tuple(full.shape)
                dtype = full.dtype
                device = full.device
                chunk_specs.append((chunk, shape, dtype, device))
                if group_rank == owner:
                    if not nesterov and full.dtype == torch.bfloat16:
                        full = full.clone()
                    my_full = full
                else:
                    del full

            # Step 2: All active owners run Newton-Schulz concurrently.
            my_ortho: Optional[Tensor] = None
            if my_full is not None:
                my_ortho = _run_newton_schulz(
                    my_full, group, backend, reuse_ns_buffers=reuse_ns_buffers
                ).contiguous()
                del my_full

            # Step 3: Broadcast each owner's orthogonalized result and slice locally.
            for owner, (chunk, shape, _in_dtype, device) in enumerate(chunk_specs):
                src_global = dist.get_global_rank(flat_group, owner)
                # Newton-Schulz outputs bfloat16 when using the CUDA/torch NS path;
                # agree on exact output dtype via the owner's tensor or standard bf16/fp32.
                if group_rank == owner:
                    assert my_ortho is not None
                    out_dtype = my_ortho.dtype
                    dtype_code = torch.tensor(
                        [0 if out_dtype == torch.bfloat16 else 1],
                        dtype=torch.int8,
                        device=device,
                    )
                else:
                    dtype_code = torch.empty(1, dtype=torch.int8, device=device)
                dist.broadcast(dtype_code, src=src_global, group=flat_group)
                out_dtype = (
                    torch.bfloat16 if int(dtype_code.item()) == 0 else torch.float32
                )
                buf_tensor = (
                    my_ortho
                    if group_rank == owner
                    else torch.empty(shape, dtype=out_dtype, device=device)
                )
                dist.broadcast(buf_tensor, src=src_global, group=flat_group)
                _apply_ortho_to_chunk(chunk, buf_tensor, lr, weight_decay, adjust_lr_fn)
                if group_rank != owner:
                    del buf_tensor
            my_ortho = None


class ShardedMuon(optim.Muon):
    """Muon supporting plain tensors and 1D/2D+ matrix DTensors with owner-sharded NS."""

    def __init__(
        self,
        params,
        *,
        reuse_ns_buffers: bool = False,
        use_ns_kernels: bool = False,
        ns_batch_size: int = 4,
        ns_backend: Optional[str] = None,
        batch_ns_updates: Optional[bool] = None,
        **kwargs,
    ):
        super().__init__(params, **kwargs)
        if not isinstance(ns_batch_size, int) or ns_batch_size < 1:
            raise ValueError("ns_batch_size must be a positive integer")
        if batch_ns_updates is not None and not isinstance(batch_ns_updates, bool):
            raise ValueError("batch_ns_updates must be a boolean or None")
        self.reuse_ns_buffers = reuse_ns_buffers
        self.ns_batch_size = ns_batch_size
        self.ns_backend = _resolve_backend(use_ns_kernels, ns_backend)
        self.batch_ns_updates = (
            use_ns_kernels if batch_ns_updates is None else batch_ns_updates
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params: List[Tensor] = []
            grads: List[Tensor] = []
            bufs: List[Tensor] = []
            self._init_group(group, params, grads, bufs)
            plain, sharded = [], []
            for param, grad, buf in zip(params, grads, bufs):
                (sharded if isinstance(param, DTensor) else plain).append(
                    (param, grad, buf)
                )
            for param, _, _ in sharded:
                _validate_sharded_matrix(param)

            if plain:
                pp, gg, bb = (list(t) for t in zip(*plain))
                if (
                    self.reuse_ns_buffers
                    or self.ns_backend == "auto"
                    or self.batch_ns_updates
                ):
                    _single_tensor_muon_reuse_buffers(
                        pp,
                        gg,
                        bb,
                        lr=group["lr"],
                        weight_decay=group["weight_decay"],
                        momentum=group["momentum"],
                        nesterov=group["nesterov"],
                        ns_coefficients=group["ns_coefficients"],
                        ns_steps=group["ns_steps"],
                        eps=group["eps"],
                        adjust_lr_fn=group["adjust_lr_fn"],
                        has_complex=False,
                        backend=self.ns_backend,
                        batch_ns_updates=self.batch_ns_updates,
                        ns_batch_size=self.ns_batch_size,
                    )
                else:
                    _single_tensor_muon_preserving_momentum(
                        pp,
                        gg,
                        bb,
                        lr=group["lr"],
                        weight_decay=group["weight_decay"],
                        momentum=group["momentum"],
                        nesterov=group["nesterov"],
                        ns_coefficients=group["ns_coefficients"],
                        ns_steps=group["ns_steps"],
                        eps=group["eps"],
                        adjust_lr_fn=group["adjust_lr_fn"],
                        has_complex=False,
                    )
            if sharded:
                chunks = _batched_sharded_matrices(
                    sharded, self.ns_batch_size if self.batch_ns_updates else 1
                )
                step_sharded_muon(
                    chunks,
                    group,
                    self.ns_backend,
                    reuse_ns_buffers=self.reuse_ns_buffers,
                )
        return loss
