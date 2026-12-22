"""Deterministic bucketed FP32 staging and pinned-CPU offload for GPU updates."""

from collections import deque
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.optim import SGD, AdamW, Optimizer

from astrai.parallel.runtime.gradients import parameter_gradient

DEFAULT_BUCKET_CAP_MB = 128.0


def state_dtype(name: str, value: torch.Tensor, dtype: torch.dtype) -> torch.dtype:
    """Counters retain their FP32 range independently of moment storage precision."""
    if not value.is_floating_point():
        return value.dtype
    return torch.float32 if name == "step" else dtype


def to_local_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard tensor for a DTensor, or *tensor* itself if plain."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def wrap_like_dtensor(
    local_tensor: torch.Tensor, template: Optional[DTensor]
) -> torch.Tensor:
    """Wrap *local_tensor* with *template*'s DTensor mesh/placements when present."""
    if template is None:
        return local_tensor
    return DTensor.from_local(
        local_tensor,
        template.device_mesh,
        template.placements,
        shape=template.shape,
        stride=template.stride(),
        run_check=False,
    )


def cast_state(
    state: Dict[str, Any],
    dtype: torch.dtype,
    *,
    dtensor_template: Optional[DTensor] = None,
) -> Dict[str, Any]:
    """Cast floating-point state tensors (excluding ``step``) to *dtype*."""
    out: Dict[str, Any] = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            out[name] = value
            continue
        target_dtype = state_dtype(name, value, dtype)
        if isinstance(value, DTensor):
            local = value.to_local().to(dtype=target_dtype)
            out[name] = wrap_like_dtensor(local, value)
        elif dtensor_template is not None and value.ndim > 0 and name != "step":
            local = value.to(dtype=target_dtype)
            out[name] = wrap_like_dtensor(local, dtensor_template)
        else:
            out[name] = value.to(dtype=target_dtype)
    return out


def restore_state_precision(
    optimizers: Sequence[Optimizer], dtype: torch.dtype
) -> None:
    """Restore optimizer moment storage precision across all child optimizers."""
    for optimizer in optimizers:
        for parameter, state in optimizer.state.items():
            optimizer.state[parameter] = cast_state(state, dtype)


def _working_bytes(
    optimizer: Optimizer, group: Dict[str, Any], master: torch.Tensor, state: Dict
) -> int:
    """Deterministic FP32 working-set estimate for one parameter + its moments."""
    local_numel = to_local_view(master).numel()
    size = local_numel * 4
    stored = sum(
        to_local_view(value).numel()
        * (4 if value.is_floating_point() else value.element_size())
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    if not state:
        if isinstance(optimizer, AdamW):
            moments = 2 + int(group.get("amsgrad", False))
        elif isinstance(optimizer, SGD):
            moments = int(bool(group.get("momentum", 0)))
        else:
            moments = 1
        stored = size * moments
    return size + stored


def partition_group_buckets(
    optimizer: Optimizer,
    group: Dict[str, Any],
    active_params: Sequence[nn.Parameter],
    bucket_cap_bytes: int,
) -> List[List[nn.Parameter]]:
    """Deterministically pack *active_params* into byte-bounded buckets.

    Bucket boundaries depend solely on parameter sizes and optimizer type,
    never on rank-local allocator headroom, so collective matrix optimizers
    (Muon / Mano / Nora) stay in exact lockstep across all ranks.
    """
    buckets: List[List[nn.Parameter]] = []
    current: List[nn.Parameter] = []
    current_bytes = 0
    for master in active_params:
        state = optimizer.state.get(master, {})
        size = _working_bytes(optimizer, group, master, state)
        if current and current_bytes + size > bucket_cap_bytes:
            buckets.append(current)
            current = []
            current_bytes = 0
        current.append(master)
        current_bytes += size
    if current:
        buckets.append(current)
    return buckets


def _upload_tensor(
    value: torch.Tensor,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
    *,
    non_blocking: bool = True,
) -> torch.Tensor:
    return value.to(device=device, dtype=dtype, non_blocking=non_blocking)


def _store_pinned(
    value: torch.Tensor,
    destination: Optional[torch.Tensor] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    local = to_local_view(value)
    target_dtype = dtype or local.dtype
    if (
        destination is None
        or destination.shape != local.shape
        or destination.dtype != target_dtype
    ):
        destination = torch.empty(
            local.shape, dtype=target_dtype, device="cpu", pin_memory=True
        )
    destination.copy_(local, non_blocking=True)
    if local.is_cuda:
        local.record_stream(torch.cuda.current_stream(local.device))
    return destination


def _step_optimizer_on_bucket(
    optimizer: Optimizer,
    group: Dict[str, Any],
    bucket_params: List[nn.Parameter],
    saved_steps: Any,
) -> None:
    """Execute one batched/fused ``optimizer.step()`` restricted to *bucket_params*.

    Preserves group-level step counters (e.g. ``Mano``'s alternating-axis
    ``group["steps"]``) by keeping the pre-step value across all buckets of a
    group and letting the caller advance it once after the group finishes.
    """
    all_groups = optimizer.param_groups
    original_params = group["params"]
    other_originals = [(g, g["params"]) for g in all_groups if g is not group]
    try:
        for other_group, _ in other_originals:
            other_group["params"] = []
        group["params"] = bucket_params
        if saved_steps is not None:
            group["steps"] = saved_steps
        optimizer.step()
    finally:
        group["params"] = original_params
        for other_group, orig in other_originals:
            other_group["params"] = orig


class BucketedStagingEngine:
    """Bounded-memory bucketed FP32 staging for both GPU low-precision and CPU offload.

    Unifies two previously fragmented paths into one deterministic pipeline:
    1. **Resident low-precision storage** (``cpu_offload=False`` with BF16
       masters or BF16 moments): casts only one bucket at a time to FP32 on
       device, runs one fused/batched optimizer step, commits back to persistent
       storage dtype, and frees temporaries immediately.
    2. **Pinned-CPU offload** (``cpu_offload=True`` on CUDA): overlaps
       ``upload_stream`` (H2D + FP32 cast), ``compute_stream`` (batched/fused
       GPU update), and ``download_stream`` (cast + D2H to pinned host memory)
       with double-buffered slots, draining all events before ``step()`` returns.

    Works uniformly on plain tensors and multi-dimensional ``DTensor`` shards
    (preserving mesh/placements metadata during updates while storing only local
    shards persistently).
    """

    def __init__(
        self,
        model_params: Sequence[nn.Parameter],
        master_params: Sequence[nn.Parameter],
        optimizers: Sequence[Optimizer],
        *,
        master_dtype: torch.dtype = torch.float32,
        state_dtype: torch.dtype = torch.float32,
        cpu_offload: bool = False,
        bucket_cap_mb: float = DEFAULT_BUCKET_CAP_MB,
    ):
        if bucket_cap_mb <= 0:
            raise ValueError("bucket_cap_mb must be positive")
        self.models: Dict[nn.Parameter, nn.Parameter] = dict(
            zip(master_params, model_params)
        )
        self.dtensor_templates: Dict[nn.Parameter, Optional[DTensor]] = {
            master: model if isinstance(model, DTensor) else None
            for master, model in self.models.items()
        }
        self.optimizers = tuple(optimizers)
        self.master_dtype = master_dtype
        self.state_dtype = state_dtype
        self.cpu_offload = cpu_offload
        self.bucket_cap_bytes = max(1, int(bucket_cap_mb * 1024 * 1024))
        self.device = (
            to_local_view(model_params[0]).device
            if model_params
            else torch.device("cpu")
        )
        self._use_cuda_streams = self.cpu_offload and self.device.type == "cuda"
        if self._use_cuda_streams:
            self.upload_stream = torch.cuda.Stream(device=self.device)
            self.download_stream = torch.cuda.Stream(device=self.device)
        else:
            self.upload_stream = None
            self.download_stream = None

    def pin_state(self) -> None:
        """Ensure all persistent CPU optimizer state tensors are page-locked."""
        if not self._use_cuda_streams:
            return
        for optimizer in self.optimizers:
            for state in optimizer.state.values():
                for name, value in state.items():
                    if isinstance(value, torch.Tensor):
                        local = to_local_view(value).to(
                            device="cpu",
                            dtype=state_dtype(name, value, self.state_dtype),
                        )
                        state[name] = local if local.is_pinned() else local.pin_memory()

    @torch.no_grad()
    def step(self) -> None:
        if self._use_cuda_streams:
            self._step_offloaded_cuda()
        else:
            self._step_resident_bucketed()

    def _prepare_grad_fp32(
        self, model: nn.Parameter, template: Optional[DTensor]
    ) -> Optional[torch.Tensor]:
        gradient = parameter_gradient(model)
        if gradient is None:
            return None
        if isinstance(gradient, DTensor):
            local = (
                gradient.to_local().detach().to(device=self.device, dtype=torch.float32)
            )
            return wrap_like_dtensor(local, gradient)
        local = gradient.detach().to(device=self.device, dtype=torch.float32)
        return wrap_like_dtensor(local, template)

    @torch.no_grad()
    def _step_resident_bucketed(self) -> None:
        """Bucketed FP32 staging on resident device (or CPU-only offload)."""
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                active = [
                    master
                    for master in group["params"]
                    if parameter_gradient(self.models[master]) is not None
                ]
                if not active:
                    continue
                saved_steps = group.get("steps")
                buckets = partition_group_buckets(
                    optimizer, group, active, self.bucket_cap_bytes
                )
                for bucket in buckets:
                    work_params: List[nn.Parameter] = []
                    work_to_master: Dict[nn.Parameter, nn.Parameter] = {}
                    try:
                        for master in bucket:
                            model = self.models[master]
                            template = self.dtensor_templates[master]
                            target_dev = to_local_view(model).device
                            fp32_local = to_local_view(master.data).to(
                                device=target_dev, dtype=torch.float32
                            )
                            # Build a fresh FP32 Parameter (never mutate
                            # master.data on a DTensor, which leaves _spec
                            # pointing at the old dtype).
                            work_param = nn.Parameter(
                                wrap_like_dtensor(fp32_local, template),
                                requires_grad=False,
                            )
                            work_param.grad = self._prepare_grad_fp32(model, template)
                            work_params.append(work_param)
                            work_to_master[work_param] = master

                            state = optimizer.state.get(master)
                            if state:
                                fp32_state: Dict[str, Any] = {}
                                for name, value in state.items():
                                    if not isinstance(value, torch.Tensor):
                                        fp32_state[name] = value
                                        continue
                                    val_dtype = state_dtype(name, value, torch.float32)
                                    val_local = to_local_view(value).to(
                                        device=target_dev, dtype=val_dtype
                                    )
                                    if (
                                        template is not None
                                        and val_local.ndim > 0
                                        and name != "step"
                                    ):
                                        fp32_state[name] = wrap_like_dtensor(
                                            val_local, template
                                        )
                                    else:
                                        fp32_state[name] = val_local
                                optimizer.state[work_param] = fp32_state

                        _step_optimizer_on_bucket(
                            optimizer, group, work_params, saved_steps
                        )

                        for work_param in work_params:
                            master = work_to_master[work_param]
                            model = self.models[master]
                            updated_local = to_local_view(work_param.data)
                            dst_master_local = to_local_view(master.data)
                            if dst_master_local.data_ptr() != updated_local.data_ptr():
                                dst_master_local.copy_(updated_local)
                            # Publish updated master (including its persistent
                            # quantization) back to the compute weight view.
                            if model is not master:
                                model_local = to_local_view(model.data)
                                if (
                                    model_local.data_ptr()
                                    != dst_master_local.data_ptr()
                                ):
                                    model_local.copy_(dst_master_local)

                            new_state = optimizer.state.pop(work_param, None)
                            if new_state:
                                persistent_dev = dst_master_local.device
                                template = self.dtensor_templates[master]
                                persisted_state: Dict[str, Any] = {}
                                for name, value in new_state.items():
                                    if not isinstance(value, torch.Tensor):
                                        persisted_state[name] = value
                                        continue
                                    target_dt = state_dtype(
                                        name, value, self.state_dtype
                                    )
                                    local_val = to_local_view(value).to(
                                        device=persistent_dev, dtype=target_dt
                                    )
                                    if (
                                        not self.cpu_offload
                                        and template is not None
                                        and local_val.ndim > 0
                                        and name != "step"
                                    ):
                                        persisted_state[name] = wrap_like_dtensor(
                                            local_val, template
                                        )
                                    else:
                                        persisted_state[name] = local_val
                                optimizer.state[master] = persisted_state
                    finally:
                        for work_param in work_params:
                            work_param.grad = None
                            optimizer.state.pop(work_param, None)

                if saved_steps is not None:
                    group["steps"] = saved_steps + 1

    @torch.no_grad()
    def _step_offloaded_cuda(self) -> None:
        """Double-buffered pinned-CPU <-> GPU bucket pipeline on CUDA streams."""
        compute = torch.cuda.current_stream(self.device)
        pending: deque = deque()

        def drain() -> None:
            complete, _live_refs = pending.popleft()
            complete.synchronize()

        try:
            for optimizer in self.optimizers:
                for group in optimizer.param_groups:
                    active = [
                        master
                        for master in group["params"]
                        if parameter_gradient(self.models[master]) is not None
                    ]
                    if not active:
                        continue
                    saved_steps = group.get("steps")
                    buckets = partition_group_buckets(
                        optimizer, group, active, self.bucket_cap_bytes
                    )
                    for bucket in buckets:
                        while len(pending) >= 2:
                            drain()

                        host_masters: Dict[nn.Parameter, torch.Tensor] = {}
                        host_states: Dict[nn.Parameter, Dict[str, Any]] = {}
                        gpu_refs: List[torch.Tensor] = []
                        download_refs: List[torch.Tensor] = []
                        work_params: List[nn.Parameter] = []
                        master_to_work: Dict[nn.Parameter, nn.Parameter] = {}

                        try:
                            with torch.cuda.stream(self.upload_stream):
                                uploaded_masters: Dict[nn.Parameter, torch.Tensor] = {}
                                uploaded_states: Dict[nn.Parameter, Dict[str, Any]] = {}
                                for master in bucket:
                                    host = master.data
                                    state = dict(optimizer.state.get(master, {}))
                                    host_masters[master] = host
                                    host_states[master] = state
                                    gpu_m = _upload_tensor(
                                        to_local_view(host), self.device, torch.float32
                                    )
                                    uploaded_masters[master] = gpu_m
                                    gpu_refs.append(gpu_m)
                                    gpu_s: Dict[str, Any] = {}
                                    for name, value in state.items():
                                        if isinstance(value, torch.Tensor):
                                            gpu_v = _upload_tensor(
                                                to_local_view(value),
                                                self.device,
                                                state_dtype(name, value, torch.float32),
                                            )
                                            gpu_s[name] = gpu_v
                                            gpu_refs.append(gpu_v)
                                        else:
                                            gpu_s[name] = value
                                    uploaded_states[master] = gpu_s
                                uploaded = torch.cuda.Event()
                                uploaded.record()

                            compute.wait_event(uploaded)
                            for ref in gpu_refs:
                                ref.record_stream(compute)

                            for master in bucket:
                                model = self.models[master]
                                template = self.dtensor_templates[master]
                                work_param = nn.Parameter(
                                    wrap_like_dtensor(
                                        uploaded_masters[master], template
                                    ),
                                    requires_grad=False,
                                )
                                work_param.grad = self._prepare_grad_fp32(
                                    model, template
                                )
                                work_params.append(work_param)
                                master_to_work[master] = work_param

                                staged_state: Dict[str, Any] = {}
                                for name, value in uploaded_states[master].items():
                                    if (
                                        isinstance(value, torch.Tensor)
                                        and template is not None
                                        and value.ndim > 0
                                        and name != "step"
                                    ):
                                        staged_state[name] = wrap_like_dtensor(
                                            value, template
                                        )
                                    else:
                                        staged_state[name] = value
                                if staged_state:
                                    optimizer.state[work_param] = staged_state

                            _step_optimizer_on_bucket(
                                optimizer, group, work_params, saved_steps
                            )

                            # Publish updated weights to GPU model parameters
                            # using persistent master precision rounding.
                            for master in bucket:
                                model = self.models[master]
                                host = host_masters[master]
                                work_param = master_to_work[master]
                                updated_local = to_local_view(work_param.data)
                                to_local_view(model.data).copy_(
                                    updated_local.to(dtype=host.dtype)
                                )

                            computed = torch.cuda.Event()
                            computed.record(compute)

                            new_host_states: Dict[nn.Parameter, Dict[str, Any]] = {}
                            download_refs = list(gpu_refs)
                            with torch.cuda.stream(self.download_stream):
                                self.download_stream.wait_event(computed)
                                for master in bucket:
                                    host = host_masters[master]
                                    state = host_states[master]
                                    work_param = master_to_work[master]
                                    updated_local = to_local_view(
                                        work_param.data
                                    ).detach()
                                    download_refs.append(updated_local)
                                    _store_pinned(updated_local, host)
                                    updated_state: Dict[str, Any] = {}
                                    for name, value in optimizer.state.get(
                                        work_param, {}
                                    ).items():
                                        if isinstance(value, torch.Tensor):
                                            local_v = to_local_view(value).detach()
                                            download_refs.append(local_v)
                                            updated_state[name] = _store_pinned(
                                                local_v,
                                                state.get(name),
                                                state_dtype(
                                                    name, local_v, self.state_dtype
                                                ),
                                            )
                                        else:
                                            updated_state[name] = value
                                    new_host_states[master] = updated_state
                                complete = torch.cuda.Event()
                                complete.record()

                            for master, updated_state in new_host_states.items():
                                optimizer.state[master] = updated_state
                            pending.append((complete, download_refs))
                        finally:
                            for work_param in work_params:
                                work_param.grad = None
                                optimizer.state.pop(work_param, None)
                        del gpu_refs, download_refs

                    if saved_steps is not None:
                        group["steps"] = saved_steps + 1
        finally:
            while pending:
                drain()
            self.upload_stream.synchronize()
            self.download_stream.synchronize()
            compute.synchronize()


# Backwards-compatible alias for direct imports.
CPUStateOffload = BucketedStagingEngine
