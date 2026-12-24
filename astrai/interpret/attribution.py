"""Weight sensitivity, Attribution Patching (AtP), Knowledge Neurons, and exact patching."""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from astrai.interpret.core import (
    HookSession,
    LogitObjective,
    ensure_batch_ids,
    extract_hidden,
    model_device,
    resolve_decoder_layers,
    resolve_layer_indices,
    resolve_mlp_down,
    resolve_module_by_spec,
)


@dataclass
class ParameterSensitivity:
    """First-order gradient sensitivity for a single parameter tensor."""

    name: str
    shape: Tuple[int, ...]
    grad_norm: float
    taylor_score: float
    top_out_channels: List[Tuple[int, float]] = field(default_factory=list)
    top_in_channels: List[Tuple[int, float]] = field(default_factory=list)


@dataclass
class SensitivityReport:
    """Result of a single-backward weight sensitivity scan."""

    objective_value: float
    parameters: List[ParameterSensitivity]
    grads: Dict[str, Tensor] = field(default_factory=dict)


@dataclass
class ComponentScore:
    """Causal attribution or exact patching score for one ``(layer, component)``."""

    layer: int
    component: str
    score: float
    pos_score: float = 0.0
    recovery: Optional[float] = None


@dataclass
class NeuronScore:
    """Attribution score for one SwiGLU intermediate neuron in ``mlp.down``."""

    layer: int
    neuron: int
    score: float
    activation: float


@dataclass
class PatchingReport:
    """Clean/corrupt causal scores for AtP or exact activation patching."""

    clean_score: float
    corrupt_score: float
    components: List[ComponentScore]
    neurons: List[NeuronScore] = field(default_factory=list)


def weight_sensitivity(
    model: nn.Module,
    input_ids: Tensor,
    objective: LogitObjective,
    *,
    param_filter: Optional[Callable[[str], bool]] = None,
    top_k_params: int = 20,
    top_k_channels: int = 16,
    return_grads: bool = False,
) -> SensitivityReport:
    """Rank parameters by first-order sensitivity ``d f(z_t) / d W`` in one backward."""
    sliced_ids, local_obj, _ = objective.slice_inputs(input_ids, model_device(model))
    matcher = param_filter if param_filter is not None else (lambda _n: True)
    results: List[ParameterSensitivity] = []
    grads: Dict[str, Tensor] = {}

    with HookSession(model, enable_grad=True, grad_params=matcher):
        score = local_obj.compute(model(sliced_ids)["logits"])
        obj_value = float(score.detach().item())
        score.backward()

        for name, param in model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            g = param.grad.detach().float()
            out_ch: List[Tuple[int, float]] = []
            in_ch: List[Tuple[int, float]] = []
            if g.ndim == 2 and top_k_channels > 0:
                rv, ri = torch.topk(g.norm(dim=1), k=min(top_k_channels, g.shape[0]))
                cv, ci = torch.topk(g.norm(dim=0), k=min(top_k_channels, g.shape[1]))
                out_ch = [(int(i), float(v)) for i, v in zip(ri.tolist(), rv.tolist())]
                in_ch = [(int(i), float(v)) for i, v in zip(ci.tolist(), cv.tolist())]
            results.append(
                ParameterSensitivity(
                    name=name,
                    shape=tuple(param.shape),
                    grad_norm=float(g.norm().item()),
                    taylor_score=float((g * param.detach().float()).norm().item()),
                    top_out_channels=out_ch,
                    top_in_channels=in_ch,
                )
            )
            if return_grads:
                grads[name] = g.cpu()

    results.sort(key=lambda item: item.taylor_score, reverse=True)
    if top_k_params > 0:
        results = results[:top_k_params]
    return SensitivityReport(objective_value=obj_value, parameters=results, grads=grads)


def _validate_pair(
    clean_ids: Tensor,
    corrupt_ids: Tensor,
    objective: LogitObjective,
    device: torch.device,
) -> Tuple[Tensor, Tensor, LogitObjective, int]:
    clean_full = ensure_batch_ids(clean_ids, device)
    corrupt_full = ensure_batch_ids(corrupt_ids, device)
    if clean_full.shape != corrupt_full.shape:
        raise ValueError(
            f"clean_ids and corrupt_ids shape mismatch: "
            f"{tuple(clean_full.shape)} vs {tuple(corrupt_full.shape)}"
        )
    clean_sliced, local_obj, pos = objective.slice_inputs(clean_full, device)
    return clean_sliced, corrupt_full[:, : pos + 1], local_obj, pos


def attribution_patching(
    model: nn.Module,
    clean_ids: Tensor,
    corrupt_ids: Tensor,
    objective: LogitObjective,
    *,
    layers: Optional[Sequence[int]] = None,
    include_mlp_neurons: bool = False,
    top_k_neurons: int = 32,
    expert: Optional[str] = None,
) -> PatchingReport:
    """First-order Attribution Patching (AtP) in 2 forward passes and 1 backward pass."""
    clean_s, corrupt_s, local_obj, pos = _validate_pair(
        clean_ids, corrupt_ids, objective, model_device(model)
    )
    resolved = resolve_layer_indices(model, layers)
    decoder_layers = resolve_decoder_layers(model)

    with HookSession(model) as s1:
        clean_rec = s1.record(
            resolved, attn=True, mlp=True, mlp_keys=include_mlp_neurons, expert=expert
        )
        clean_score = float(local_obj.compute(model(clean_s)["logits"]).item())

    corrupt_acts: Dict[Tuple[int, str], Tensor] = {}
    corrupt_grads: Dict[Tuple[int, str], Tensor] = {}

    with HookSession(model, enable_grad=True) as s2:
        s2.enable_stream_grad()

        def _capture_grad(key: Tuple[int, str], tensor: Tensor) -> None:
            corrupt_acts[key] = tensor.detach()
            tensor.register_hook(
                lambda g, k=key: corrupt_grads.__setitem__(k, g.detach())
            )

        for idx in resolved:
            layer = decoder_layers[idx]
            s2.post_hook(
                layer.attention,
                lambda _m, _i, out, i=idx: _capture_grad(
                    (i, "attn"), extract_hidden(out)
                ),
            )
            s2.post_hook(
                layer.mlp,
                lambda _m, _i, out, i=idx: _capture_grad(
                    (i, "mlp"), extract_hidden(out)
                ),
            )
            if include_mlp_neurons:
                s2.pre_hook(
                    resolve_mlp_down(layer, expert=expert),
                    lambda _m, inp, i=idx: _capture_grad((i, "mlp_key"), inp[0]),
                )

        corrupt_obj = local_obj.compute(model(corrupt_s)["logits"])
        corrupt_score = float(corrupt_obj.detach().item())
        corrupt_obj.backward()

    components: List[ComponentScore] = []
    for idx in resolved:
        for comp, clean_map in (("attn", clean_rec.attn), ("mlp", clean_rec.mlp)):
            prod = (
                corrupt_grads[(idx, comp)].float()
                * (clean_map[idx] - corrupt_acts[(idx, comp)]).float()
            )
            components.append(
                ComponentScore(
                    layer=idx,
                    component=comp,
                    score=float(prod.sum().item()),
                    pos_score=float(prod[0, pos].sum().item()),
                )
            )
    components.sort(key=lambda c: abs(c.score), reverse=True)

    neurons: List[NeuronScore] = []
    if include_mlp_neurons:
        for idx in resolved:
            scores = (
                corrupt_grads[(idx, "mlp_key")][0, pos].float()
                * (
                    clean_rec.mlp_keys[idx][0, pos]
                    - corrupt_acts[(idx, "mlp_key")][0, pos]
                ).float()
            )
            acts = clean_rec.mlp_keys[idx][0, pos].float()
            k_top = min(top_k_neurons or scores.shape[0], scores.shape[0])
            _, indices = torch.topk(scores.abs(), k=k_top)
            for n_idx in indices.tolist():
                neurons.append(
                    NeuronScore(
                        layer=idx,
                        neuron=int(n_idx),
                        score=float(scores[n_idx].item()),
                        activation=float(acts[n_idx].item()),
                    )
                )
        neurons.sort(key=lambda n: abs(n.score), reverse=True)
        if top_k_neurons > 0:
            neurons = neurons[:top_k_neurons]

    return PatchingReport(
        clean_score=clean_score,
        corrupt_score=corrupt_score,
        components=components,
        neurons=neurons,
    )


def knowledge_neurons(
    model: nn.Module,
    input_ids: Tensor,
    objective: LogitObjective,
    *,
    layers: Sequence[int],
    steps: int = 16,
    top_k: int = 32,
    expert: Optional[str] = None,
) -> List[NeuronScore]:
    """Integrated-Gradients neuron attribution on ``mlp.down`` SwiGLU activations."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    sliced_ids, local_obj, pos = objective.slice_inputs(input_ids, model_device(model))
    resolved = resolve_layer_indices(model, layers)
    decoder_layers = resolve_decoder_layers(model)

    with HookSession(model) as s_base:
        base_rec = s_base.record(
            resolved, positions=[pos], mlp_keys=True, expert=expert
        )
        model(sliced_ids)

    neurons: List[NeuronScore] = []
    for idx in resolved:
        base_key = base_rec.mlp_keys[idx][0, 0].detach()
        down = resolve_mlp_down(decoder_layers[idx], expert=expert)
        grad_acc = torch.zeros_like(base_key, dtype=torch.float32)

        for step_i in range(1, steps + 1):
            leaf = (base_key * (step_i / steps)).detach().requires_grad_(True)
            with HookSession(model, enable_grad=True) as session:

                def _scale(_m, inp):
                    k = inp[0].clone()
                    k[0, pos] = leaf
                    return (k, *inp[1:])

                session.pre_hook(down, _scale)
                local_obj.compute(model(sliced_ids)["logits"]).backward()
            if leaf.grad is not None:
                grad_acc.add_(leaf.grad.detach().float())

        attr = base_key.float() * (grad_acc / steps)
        k_top = min(top_k or attr.shape[0], attr.shape[0])
        _, indices = torch.topk(attr.abs(), k=k_top)
        for n_idx in indices.tolist():
            neurons.append(
                NeuronScore(
                    layer=idx,
                    neuron=int(n_idx),
                    score=float(attr[n_idx].item()),
                    activation=float(base_key[n_idx].float().item()),
                )
            )

    neurons.sort(key=lambda n: abs(n.score), reverse=True)
    return neurons[:top_k] if top_k > 0 else neurons


def activation_patching(
    model: nn.Module,
    clean_ids: Tensor,
    corrupt_ids: Tensor,
    objective: LogitObjective,
    *,
    targets: Sequence[Tuple[int, str]],
    patch_all_positions: bool = True,
    expert: Optional[str] = None,
) -> PatchingReport:
    """Exact causal activation patching for candidate ``(layer, component)`` pairs."""
    clean_s, corrupt_s, local_obj, pos = _validate_pair(
        clean_ids, corrupt_ids, objective, model_device(model)
    )
    clean_cache: Dict[Tuple[int, str], Tensor] = {}

    with HookSession(model) as s_clean:
        for layer_idx, comp in targets:
            mod = resolve_module_by_spec(model, layer_idx, comp, expert=expert)
            s_clean.post_hook(
                mod,
                lambda _m, _i, out, k=(layer_idx, comp): clean_cache.__setitem__(
                    k, extract_hidden(out).detach().clone()
                ),
            )
        clean_score = float(local_obj.compute(model(clean_s)["logits"]).item())

    with HookSession(model):
        corrupt_score = float(local_obj.compute(model(corrupt_s)["logits"]).item())

    gap = clean_score - corrupt_score
    components: List[ComponentScore] = []
    for layer_idx, comp in targets:
        rep = clean_cache[(layer_idx, comp)]
        mod = resolve_module_by_spec(model, layer_idx, comp, expert=expert)
        with HookSession(model) as s_patch:

            def _swap(_m, _i, out):
                h = rep.clone() if patch_all_positions else extract_hidden(out).clone()
                if not patch_all_positions:
                    h[:, pos] = rep[:, pos]
                return {**out, "hidden_states": h} if isinstance(out, dict) else h

            s_patch.post_hook(mod, _swap)
            patched = float(local_obj.compute(model(corrupt_s)["logits"]).item())

        delta = patched - corrupt_score
        components.append(
            ComponentScore(
                layer=layer_idx,
                component=comp,
                score=delta,
                pos_score=patched,
                recovery=delta / gap if abs(gap) > 1e-12 else 0.0,
            )
        )

    return PatchingReport(
        clean_score=clean_score, corrupt_score=corrupt_score, components=components
    )
