import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor
from torch.distributed.tensor import DTensor, Partial, Replicate
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from astrai.model.components.mlp import RouterStats
from astrai.parallel.runtime.gradients import parameter_gradient
from astrai.parallel.sharding import global_grad_norm, is_shard_placement, local_view


def grad_norm(
    model: nn.Module, per_param: bool = False
) -> Union[float, Dict[str, float]]:
    grads = [
        g.detach()
        for p in model.parameters()
        if (g := parameter_gradient(p)) is not None
    ]
    if not grads:
        return 0.0

    total = float(global_grad_norm(grads).item())
    if per_param:
        norms = {}
        for name, param in model.named_parameters():
            gradient = parameter_gradient(param)
            norms[name] = (
                float(global_grad_norm([gradient.detach()]).item())
                if gradient is not None
                else 0.0
            )
        norms["total"] = total
        return norms
    return total


def ctx_get_loss(ctx):
    return ctx.loss


def ctx_get_lr(ctx):
    return ctx.optimizer.param_groups[-1]["lr"]


def ctx_get_val_loss(ctx):
    return ctx.val_loss


def ctx_get_grad_norm(ctx):
    return ctx.grad_norm


def ctx_get_grad_snr(ctx):
    return getattr(ctx, "grad_snr_value", None)


def ctx_get_moe_metric(ctx, key):
    return ctx.strategy._moe_metrics.get(key)


def collect_moe_diagnostics(
    router_stats_list: List[RouterStats],
) -> Dict[str, float]:
    """Collect MoE routing diagnostic metrics from per-layer router stats.

    Args:
        router_stats_list: One :class:`RouterStats` dict per MoE layer with
            keys ``probs`` (N, E) and ``topk_indices`` (N, K), both detached.

    Returns:
        Dict with keys: router_entropy, dead_expert_fraction,
        load_imbalance_mean, load_imbalance_max. Values are averaged
        across layers.
    """
    layer_entropies: List[Tensor] = []
    layer_dead_fractions: List[Tensor] = []
    layer_imbalance_means: List[Tensor] = []
    layer_imbalance_maxs: List[Tensor] = []

    for stats in router_stats_list:
        probs = stats["probs"].float()
        topk_indices = stats["topk_indices"]
        num_experts = probs.shape[-1]
        if num_experts == 0:
            continue
        probs = probs.reshape(-1, num_experts)
        if probs.numel() == 0:
            continue

        entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean()

        flat_experts = topk_indices.reshape(-1)
        expert_counts = probs.new_zeros(num_experts).scatter_add_(
            0, flat_experts, probs.new_ones(flat_experts.numel())
        )
        ideal_load = expert_counts.mean().clamp_min(1.0)
        load_ratios = expert_counts / ideal_load
        imbalance_mean = (load_ratios - 1.0).abs().mean()
        imbalance_max = load_ratios.max()
        dead_fraction = (expert_counts == 0).float().mean()

        layer_entropies.append(entropy)
        layer_dead_fractions.append(dead_fraction)
        layer_imbalance_means.append(imbalance_mean)
        layer_imbalance_maxs.append(imbalance_max)

    if not layer_entropies:
        return {}

    router_entropy, dead_expert_fraction, load_imbalance_mean, load_imbalance_max = (
        torch.stack(
            [
                torch.stack(layer_entropies).mean(),
                torch.stack(layer_dead_fractions).mean(),
                torch.stack(layer_imbalance_means).mean(),
                torch.stack(layer_imbalance_maxs).mean(),
            ]
        ).tolist()
    )
    return {
        "router_entropy": float(router_entropy),
        "dead_expert_fraction": float(dead_expert_fraction),
        "load_imbalance_mean": float(load_imbalance_mean),
        "load_imbalance_max": float(load_imbalance_max),
    }


class GradSNRTracker:
    """Temporal SNR of fixed sampled coordinates of the reduced update gradient.

    At most 65,536 coordinates are sampled across all trainable parameters.
    This measures EMA stability along a changing training trajectory, including
    clipping. It is not a fixed-weight noise scale or an optimal batch size.
    Proposed observations remain separate until the trainer commits an update.
    """

    def __init__(
        self, beta: float = 0.999, eps: float = 1e-8, max_samples: int = 65536
    ):
        if not 0 <= beta < 1 or eps <= 0 or max_samples <= 0:
            raise ValueError("invalid gradient SNR decay, epsilon or sample count")
        self.beta, self.eps, self.max_samples = beta, eps, max_samples
        self.interval = 1
        self.last_step = 0
        self.last_observation_step = 0
        self.observations = 0
        self._first = None
        self._second = None
        self._layout = None
        self._plan = None
        self._indices = None
        self._pending = None

    def _sample(self, model):
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module
        parameters = [
            (name, p) for name, p in model.named_parameters() if p.requires_grad
        ]
        layout = [(name, tuple(p.shape)) for name, p in parameters]
        if self._layout is not None and layout != self._layout:
            raise ValueError("gradient SNR parameter layout changed")
        if not parameters:
            return torch.empty(0)
        device = local_view(parameters[0][1]).device
        if any(local_view(p).device != device for _, p in parameters):
            raise ValueError("gradient SNR requires parameters on one device per rank")
        if self._plan is None:
            total = sum(p.numel() for _, p in parameters)
            count = min(total, self.max_samples)
            if not count:
                return torch.empty(0, device=device)
            # One reproducible random coordinate in each equal-width stratum.
            if self._indices is None:
                generator = torch.Generator().manual_seed(3407)
                indices = (
                    (
                        torch.arange(count, dtype=torch.float64)
                        + torch.rand(count, dtype=torch.float64, generator=generator)
                    )
                    * (total / count)
                ).long()
            else:
                indices = self._indices.cpu()
            self._plan = []
            offset = 0
            for _, parameter in parameters:
                end = offset + parameter.numel()
                left, right = torch.searchsorted(
                    indices, torch.tensor([offset, end])
                ).tolist()
                self._plan.append((offset, left, right))
                offset = end
            self._indices = indices.to(device)
            self._layout = layout
        samples = torch.zeros(self._indices.numel(), dtype=torch.float32, device=device)
        sharded_partials: Dict[Tuple, Tensor] = {}
        for (_, parameter), (offset, left, right) in zip(parameters, self._plan):
            gradient = parameter_gradient(parameter)
            if left == right or gradient is None:
                continue
            indices = self._indices[left:right] - offset
            if isinstance(gradient, DTensor):
                if any(isinstance(pl, Partial) for pl in gradient.placements):
                    gradient = gradient.redistribute(
                        gradient.device_mesh,
                        [
                            Replicate() if isinstance(pl, Partial) else pl
                            for pl in gradient.placements
                        ],
                    )
                shard_dims = tuple(
                    dim
                    for dim, pl in enumerate(gradient.placements)
                    if is_shard_placement(pl)
                )
                local_grad = local_view(gradient.detach())
                if shard_dims:
                    key = (id(gradient.device_mesh), gradient.device_mesh, shard_dims)
                    target = sharded_partials.setdefault(key, torch.zeros_like(samples))
                    if local_grad.numel() > 0:
                        local_shape, global_offset = (
                            compute_local_shape_and_global_offset(
                                gradient.shape,
                                gradient.device_mesh,
                                gradient.placements,
                            )
                        )
                        coords = torch.unravel_index(indices, gradient.shape)
                        in_local = torch.ones_like(indices, dtype=torch.bool)
                        for c, off, size in zip(coords, global_offset, local_shape):
                            in_local &= (c >= off) & (c < off + size)
                        if in_local.any():
                            local_coords = tuple(
                                c[in_local] - off
                                for c, off in zip(coords, global_offset)
                            )
                            slot = torch.arange(left, right, device=device)[in_local]
                            target[slot] = local_grad[local_coords].float()
                    continue
                gradient = local_grad
            else:
                gradient = gradient.detach()
            values = (
                gradient.view(-1).index_select(0, indices)
                if gradient.is_contiguous()
                else gradient[torch.unravel_index(indices, gradient.shape)]
            )
            samples[left:right] = values.float()
        for (_, mesh, shard_dims), buf in sharded_partials.items():
            reduced = buf
            if reduced.device.type != mesh.device_type:
                mesh_dev = (
                    torch.device("cuda", torch.cuda.current_device())
                    if mesh.device_type == "cuda"
                    else torch.device(mesh.device_type)
                )
                reduced = reduced.to(mesh_dev)
            for dim in shard_dims:
                dist.all_reduce(
                    reduced, op=dist.ReduceOp.SUM, group=mesh.get_group(dim)
                )
            samples.add_(reduced.to(samples.device))
        return samples

    def _snr(self, first, second, observations) -> Optional[float]:
        if observations < 2:
            return None
        signal, power = torch.stack((first.double().square().sum(), second)).tolist()
        noise = max(power - signal, 0.0)
        floor = max(self.eps, 8 * torch.finfo(first.dtype).eps)
        if (
            not all(math.isfinite(x) for x in (signal, noise))
            or power <= 0
            or signal <= floor * power
            or noise <= floor * power
        ):
            return None
        return 10 * math.log10(signal / noise)

    @torch.no_grad()
    def stage(self, model: nn.Module, *, step_span: int = 1) -> Optional[float]:
        if step_span <= 0:
            raise ValueError("step_span must be positive")
        self.discard()
        gradient = self._sample(model)
        if not gradient.numel() or not torch.isfinite(gradient).all().item():
            return None
        # Convert before squaring: a FP32 reduction cannot repair BF16 overflow.
        second = gradient.double().square().sum()
        if self._first is None:
            first = gradient
        else:
            beta = self.beta**step_span
            first = (
                self._first.to(gradient.device).mul(beta).add_(gradient, alpha=1 - beta)
            )
            second = (
                self._second.to(gradient.device).mul(beta).add_(second, alpha=1 - beta)
            )
        count = self.observations + 1
        self._pending = (first, second, count)
        return self._snr(first, second, count)

    def commit(self, step: int) -> None:
        if self._pending is not None:
            self._first, self._second, self.observations = self._pending
            self.last_observation_step = step
        self.last_step = step
        self.discard()

    def discard(self) -> None:
        self._pending = None

    def update(self, model: nn.Module, *, step_span: int = 1) -> None:
        """Observe and immediately commit, for standalone diagnostics."""
        if step_span <= 0:
            raise ValueError("step_span must be positive")
        step = self.last_step + step_span
        self.stage(model, step_span=step - self.last_observation_step)
        self.commit(step)

    @property
    def snr(self) -> Optional[float]:
        return self._snr(self._first, self._second, self.observations)

    def state_dict(self) -> Dict:
        return dict(
            version=1,
            beta=self.beta,
            eps=self.eps,
            max_samples=self.max_samples,
            interval=self.interval,
            last_step=self.last_step,
            last_observation_step=self.last_observation_step,
            observations=self.observations,
            layout=self._layout if self.observations else None,
            indices=self._indices.detach().cpu().clone() if self.observations else None,
            first=None if self._first is None else self._first.detach().cpu().clone(),
            second=None
            if self._second is None
            else self._second.detach().cpu().clone(),
        )

    def load_state_dict(self, state: Dict) -> None:
        if state["version"] != 1 or any(
            state[key] != getattr(self, key) for key in ("beta", "eps", "max_samples")
        ):
            raise ValueError("incompatible gradient SNR estimator state")
        first, second, indices = (state[key] for key in ("first", "second", "indices"))
        if first is None:
            valid = state["observations"] == 0 and second is None and indices is None
        else:
            valid = (
                first.dtype == torch.float32
                and first.ndim == 1
                and 0 < first.numel() <= self.max_samples
                and second is not None
                and second.dtype == torch.float64
                and second.ndim == 0
                and indices is not None
                and indices.dtype == torch.int64
                and indices.shape == first.shape
                and state["observations"] > 0
            )
        if (
            not valid
            or not 0 <= state["last_observation_step"] <= state["last_step"]
            or state["interval"] <= 0
        ):
            raise ValueError("invalid gradient SNR moments or cadence")
        self._first, self._second = first, second
        self._layout = state["layout"]
        self.interval, self.last_step, self.observations = (
            state[key] for key in ("interval", "last_step", "observations")
        )
        self.last_observation_step = state["last_observation_step"]
        self._plan = None
        self._indices = indices
        self.discard()
