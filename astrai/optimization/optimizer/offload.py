"""Deterministic byte-bounded FP32 staging and double-buffered pinned-CPU offload."""

from collections import deque
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn
from torch.optim import SGD, AdamW, Optimizer

from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.tensor_ops import local_view, wrap_like

DEFAULT_BUCKET_CAP_MB = 128.0


def state_dtype(name: str, value: torch.Tensor, dtype: torch.dtype) -> torch.dtype:
    """Keep step counters in FP32 regardless of moment storage precision."""
    if not value.is_floating_point():
        return value.dtype
    return torch.float32 if name == "step" else dtype


def partition_group_buckets(
    optimizer: Optimizer,
    group: Dict[str, Any],
    active_params: Sequence[nn.Parameter],
    bucket_cap_bytes: int,
) -> List[List[nn.Parameter]]:
    """Deterministically pack *active_params* into byte-bounded buckets.

    Boundaries depend only on parameter/state sizes so collective optimizers
    remain in lockstep across all ranks.
    """
    buckets: List[List[nn.Parameter]] = []
    current: List[nn.Parameter] = []
    current_bytes = 0
    for master in active_params:
        state = optimizer.state.get(master, {})
        size = local_view(master).numel() * 4
        if state:
            stored = sum(
                local_view(v).numel()
                * (4 if v.is_floating_point() else v.element_size())
                for v in state.values()
                if isinstance(v, torch.Tensor)
            )
        elif isinstance(optimizer, AdamW):
            stored = size * (2 + int(group.get("amsgrad", False)))
        elif isinstance(optimizer, SGD):
            stored = size * int(bool(group.get("momentum", 0)))
        else:
            stored = size
        working = size + stored
        if current and current_bytes + working > bucket_cap_bytes:
            buckets.append(current)
            current, current_bytes = [], 0
        current.append(master)
        current_bytes += working
    if current:
        buckets.append(current)
    return buckets


def _step_bucket(
    optimizer: Optimizer,
    group: Dict[str, Any],
    work_params: List[nn.Parameter],
    saved_steps: Any,
) -> None:
    """Run one batched/fused ``optimizer.step()`` restricted to *work_params*."""
    orig_params = group["params"]
    others = [(g, g["params"]) for g in optimizer.param_groups if g is not group]
    try:
        for other, _ in others:
            other["params"] = []
        group["params"] = work_params
        if saved_steps is not None:
            group["steps"] = saved_steps
        optimizer.step()
    finally:
        group["params"] = orig_params
        for other, orig in others:
            other["params"] = orig


def _store_pinned(
    value: torch.Tensor,
    destination: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    local = local_view(value)
    target = dtype or local.dtype
    if (
        destination is None
        or destination.shape != local.shape
        or destination.dtype != target
    ):
        destination = torch.empty(
            local.shape, dtype=target, device="cpu", pin_memory=True
        )
    destination.copy_(local, non_blocking=True)
    if local.is_cuda:
        local.record_stream(torch.cuda.current_stream(local.device))
    return destination


class BucketedStaging:
    """Bounded-memory FP32 bucketed staging for low-precision storage and CPU offload.

    Uses fresh temporary FP32 ``nn.Parameter`` views per bucket (never mutating
    ``DTensor.data`` in place) and delegates all sharding details to ``tensor_ops``.
    """

    def __init__(
        self,
        model_params: Sequence[nn.Parameter],
        master_params: Sequence[nn.Parameter],
        optimizers: Sequence[Optimizer],
        *,
        state_dtype: torch.dtype = torch.float32,
        cpu_offload: bool = False,
        bucket_cap_mb: float = DEFAULT_BUCKET_CAP_MB,
    ):
        if bucket_cap_mb <= 0:
            raise ValueError("bucket_cap_mb must be positive")
        self.models: Dict[nn.Parameter, nn.Parameter] = dict(
            zip(master_params, model_params)
        )
        self.optimizers = tuple(optimizers)
        self.state_dtype = state_dtype
        self.cpu_offload = cpu_offload
        self.bucket_cap_bytes = max(1, int(bucket_cap_mb * 1024 * 1024))
        self.device = (
            local_view(model_params[0]).device if model_params else torch.device("cpu")
        )
        self._cuda_offload = self.cpu_offload and self.device.type == "cuda"
        self.upload_stream = (
            torch.cuda.Stream(device=self.device) if self._cuda_offload else None
        )
        self.download_stream = (
            torch.cuda.Stream(device=self.device) if self._cuda_offload else None
        )

    def pin_state(self) -> None:
        if not self._cuda_offload:
            return
        for optimizer in self.optimizers:
            for state in optimizer.state.values():
                for name, value in state.items():
                    if isinstance(value, torch.Tensor):
                        local = local_view(value).to(
                            device="cpu",
                            dtype=state_dtype(name, value, self.state_dtype),
                        )
                        state[name] = local if local.is_pinned() else local.pin_memory()

    def _stage_work_param(
        self,
        master: nn.Parameter,
        fp32_local: torch.Tensor,
        staged_state: Dict[str, Any],
        optimizer: Optimizer,
    ) -> nn.Parameter:
        model = self.models[master]
        work = nn.Parameter(wrap_like(fp32_local, model), requires_grad=False)
        grad = parameter_gradient(model)
        if grad is not None:
            grad_fp32 = (
                local_view(grad)
                .detach()
                .to(device=fp32_local.device, dtype=torch.float32)
            )
            work.grad = wrap_like(grad_fp32, model)
        if staged_state:
            optimizer.state[work] = {
                name: (
                    wrap_like(value, model)
                    if isinstance(value, torch.Tensor)
                    and value.ndim > 0
                    and name != "step"
                    else value
                )
                for name, value in staged_state.items()
            }
        return work

    @torch.no_grad()
    def step(self) -> None:
        if self._cuda_offload:
            self._step_cuda_offload()
        else:
            self._step_resident()

    @torch.no_grad()
    def _step_resident(self) -> None:
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                active = [
                    m
                    for m in group["params"]
                    if parameter_gradient(self.models[m]) is not None
                ]
                if not active:
                    continue
                saved_steps = group.get("steps")
                for bucket in partition_group_buckets(
                    optimizer, group, active, self.bucket_cap_bytes
                ):
                    work_params: List[nn.Parameter] = []
                    try:
                        for master in bucket:
                            model = self.models[master]
                            dev = local_view(model).device
                            fp32_local = local_view(master.data).to(
                                device=dev, dtype=torch.float32
                            )
                            staged_state = {
                                name: (
                                    local_view(v).to(
                                        device=dev,
                                        dtype=state_dtype(name, v, torch.float32),
                                    )
                                    if isinstance(v, torch.Tensor)
                                    else v
                                )
                                for name, v in optimizer.state.get(master, {}).items()
                            }
                            work_params.append(
                                self._stage_work_param(
                                    master, fp32_local, staged_state, optimizer
                                )
                            )

                        _step_bucket(optimizer, group, work_params, saved_steps)

                        for master, work in zip(bucket, work_params):
                            model = self.models[master]
                            updated = local_view(work.data)
                            dst_master = local_view(master.data)
                            if dst_master.data_ptr() != updated.data_ptr():
                                dst_master.copy_(updated)
                            if model is not master:
                                dst_model = local_view(model.data)
                                if dst_model.data_ptr() != dst_master.data_ptr():
                                    dst_model.copy_(dst_master)
                            new_state = optimizer.state.pop(work, None)
                            if new_state:
                                dev = dst_master.device
                                optimizer.state[master] = {
                                    name: (
                                        (
                                            wrap_like(
                                                local_view(v).to(
                                                    device=dev,
                                                    dtype=state_dtype(
                                                        name, v, self.state_dtype
                                                    ),
                                                ),
                                                None
                                                if self.cpu_offload
                                                or v.ndim == 0
                                                or name == "step"
                                                else model,
                                            )
                                        )
                                        if isinstance(v, torch.Tensor)
                                        else v
                                    )
                                    for name, v in new_state.items()
                                }
                    finally:
                        for work in work_params:
                            work.grad = None
                            optimizer.state.pop(work, None)
                if saved_steps is not None:
                    group["steps"] = saved_steps + 1

    @torch.no_grad()
    def _step_cuda_offload(self) -> None:
        compute = torch.cuda.current_stream(self.device)
        pending: deque = deque()

        def drain() -> None:
            complete, _refs = pending.popleft()
            complete.synchronize()

        try:
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    active = [
                        m
                        for m in group["params"]
                        if parameter_gradient(self.models[m]) is not None
                    ]
                    if not active:
                        continue
                    saved_steps = group.get("steps")
                    for bucket in partition_group_buckets(
                        optimizer, group, active, self.bucket_cap_bytes
                    ):
                        while len(pending) >= 2:
                            drain()
                        work_params: List[nn.Parameter] = []
                        gpu_refs: List[torch.Tensor] = []
                        try:
                            with torch.cuda.stream(self.upload_stream):
                                uploaded_m: List[torch.Tensor] = []
                                uploaded_s: List[Dict[str, Any]] = []
                                host_s: List[Dict[str, Any]] = []
                                for master in bucket:
                                    gpu_m = local_view(master.data).to(
                                        device=self.device,
                                        dtype=torch.float32,
                                        non_blocking=True,
                                    )
                                    uploaded_m.append(gpu_m)
                                    gpu_refs.append(gpu_m)
                                    state = dict(optimizer.state.get(master, {}))
                                    host_s.append(state)
                                    gpu_state: Dict[str, Any] = {}
                                    for name, v in state.items():
                                        if isinstance(v, torch.Tensor):
                                            gpu_v = local_view(v).to(
                                                device=self.device,
                                                dtype=state_dtype(
                                                    name, v, torch.float32
                                                ),
                                                non_blocking=True,
                                            )
                                            gpu_state[name] = gpu_v
                                            gpu_refs.append(gpu_v)
                                        else:
                                            gpu_state[name] = v
                                    uploaded_s.append(gpu_state)
                                uploaded = torch.cuda.Event()
                                uploaded.record()

                            compute.wait_event(uploaded)
                            for ref in gpu_refs:
                                ref.record_stream(compute)

                            for master, gpu_m, gpu_state in zip(
                                bucket, uploaded_m, uploaded_s
                            ):
                                work_params.append(
                                    self._stage_work_param(
                                        master, gpu_m, gpu_state, optimizer
                                    )
                                )

                            _step_bucket(optimizer, group, work_params, saved_steps)

                            for master, work in zip(bucket, work_params):
                                local_view(self.models[master].data).copy_(
                                    local_view(work.data).to(dtype=master.dtype)
                                )

                            computed = torch.cuda.Event()
                            computed.record(compute)

                            download_refs = list(gpu_refs)
                            with torch.cuda.stream(self.download_stream):
                                self.download_stream.wait_event(computed)
                                for master, work, prev_state in zip(
                                    bucket, work_params, host_s
                                ):
                                    updated = local_view(work.data).detach()
                                    download_refs.append(updated)
                                    _store_pinned(updated, master.data, master.dtype)
                                    new_host: Dict[str, Any] = {}
                                    for name, v in optimizer.state.get(
                                        work, {}
                                    ).items():
                                        if isinstance(v, torch.Tensor):
                                            lv = local_view(v).detach()
                                            download_refs.append(lv)
                                            new_host[name] = _store_pinned(
                                                lv,
                                                prev_state.get(name),
                                                state_dtype(name, lv, self.state_dtype),
                                            )
                                        else:
                                            new_host[name] = v
                                    optimizer.state[master] = new_host
                                complete = torch.cuda.Event()
                                complete.record()
                            pending.append((complete, download_refs))
                        finally:
                            for work in work_params:
                                work.grad = None
                                optimizer.state.pop(work, None)
                    if saved_steps is not None:
                        group["steps"] = saved_steps + 1
        finally:
            while pending:
                drain()
            self.upload_stream.synchronize()
            self.download_stream.synchronize()
            compute.synchronize()
