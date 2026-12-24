"""Reversible weight patching, KeySpace, and Strategy-based editors (EditorFactory)."""

import shutil
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.factory import BaseFactory
from astrai.interpret.attribution import knowledge_neurons
from astrai.interpret.core import (
    HookSession,
    LogitObjective,
    ensure_batch_ids,
    model_device,
    resolve_decoder_layers,
    resolve_layer_indices,
    resolve_mlp_down,
    resolve_parameter_name,
)
from astrai.serialization import save_model
from astrai.tokenize import AutoTokenizer


@dataclass
class KeySpace:
    """FP32 second-moment key covariance ``E[k k^T]`` with lazy null-space basis.

    Supports both ROME covariance-weighted solving (``solve_rome``) and
    AlphaEdit null-space projection (``project_null``) from a single statistics pass.
    """

    layer: int
    covariance: Tensor
    count: int
    threshold: float = 1e-2
    relative: bool = True
    min_null_dim: int = 1
    _null_basis: Optional[Tensor] = field(default=None, init=False, repr=False)

    @property
    def dim(self) -> int:
        return int(self.covariance.shape[0])

    @property
    def null_basis(self) -> Tensor:
        if self._null_basis is None:
            cov = self.covariance.float()
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = torch.linalg.eigh(cov)
            max_eig = float(eigvals[-1].item()) if eigvals.numel() > 0 else 0.0
            cutoff = (
                self.threshold * max(max_eig, 1e-12)
                if self.relative
                else self.threshold
            )
            mask = eigvals <= cutoff
            if int(mask.sum().item()) < self.min_null_dim:
                k = min(max(self.min_null_dim, 1), eigvecs.shape[1])
                self._null_basis = eigvecs[:, :k].contiguous()
            else:
                self._null_basis = eigvecs[:, mask].contiguous()
        return self._null_basis

    @property
    def null_dim(self) -> int:
        return int(self.null_basis.shape[1])

    def solve_rome(self, key: Tensor, ridge: float = 1e-2) -> Tensor:
        """Solve ``(C + ridge * I) u = k`` in FP32."""
        cov = self.covariance.to(device=key.device, dtype=torch.float32)
        eye = torch.eye(cov.shape[0], device=key.device, dtype=torch.float32)
        return torch.linalg.solve(cov + ridge * eye, key.float())

    def project_null(self, vec: Tensor) -> Tensor:
        """Orthogonally project ``[..., dim]`` onto the background null space."""
        b = self.null_basis.to(device=vec.device, dtype=torch.float32)
        v = vec.float()
        return b @ (b.T @ v) if v.ndim == 1 else (v @ b) @ b.T

    @classmethod
    def from_batches(
        cls,
        model: nn.Module,
        batches: Iterable[Tensor],
        *,
        layers: Sequence[int],
        threshold: float = 1e-2,
        relative: bool = True,
        min_null_dim: int = 1,
        expert: Optional[str] = None,
    ) -> Dict[int, "KeySpace"]:
        """Stream background token batches to estimate ``E[k k^T]`` at ``mlp.down``."""
        device = model_device(model)
        resolved = resolve_layer_indices(model, layers)
        decoder_layers = resolve_decoder_layers(model)
        accum: Dict[int, Optional[Tensor]] = {i: None for i in resolved}
        counts: Dict[int, int] = {i: 0 for i in resolved}

        with HookSession(model) as session:
            for idx in resolved:
                down = resolve_mlp_down(decoder_layers[idx], expert=expert)

                def _make_acc(lid: int):
                    def _pre(_m, inp):
                        k = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        gram = k.T @ k
                        accum[lid] = gram if accum[lid] is None else accum[lid] + gram
                        counts[lid] += k.shape[0]

                    return _pre

                session.pre_hook(down, _make_acc(idx))

            for batch in batches:
                ids = batch.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                if ids.ndim != 2:
                    raise ValueError(f"Expected 1D/2D batch, got {tuple(ids.shape)}")
                model(ids)

        spaces: Dict[int, KeySpace] = {}
        for idx in resolved:
            cov = accum[idx]
            if cov is None or counts[idx] == 0:
                raise ValueError(f"No background keys captured for layer {idx}")
            spaces[idx] = cls(
                layer=idx,
                covariance=(cov / counts[idx]).cpu(),
                count=counts[idx],
                threshold=threshold,
                relative=relative,
                min_null_dim=min_null_dim,
            )
        return spaces


def _resolve_param(model: nn.Module, name: str) -> nn.Parameter:
    params = dict(model.named_parameters())
    if name in params:
        return params[name]
    try:
        return model.get_parameter(name)
    except AttributeError as exc:
        raise KeyError(f"Parameter {name!r} not found in model") from exc


@contextmanager
def patch_weights(model: nn.Module, deltas: Mapping[str, Tensor]):
    """In-place apply deltas and restore exact original bytes on exit (BF16-safe)."""
    originals: List[Tuple[nn.Parameter, Tensor]] = []
    seen: set[int] = set()
    with torch.no_grad():
        for name, delta in deltas.items():
            param = _resolve_param(model, name)
            if delta.shape != param.shape:
                raise ValueError(
                    f"Delta shape {tuple(delta.shape)} != param {name!r} {tuple(param.shape)}"
                )
            if id(param) not in seen:
                originals.append((param, param.detach().clone()))
                seen.add(id(param))
            param.add_(delta.to(device=param.device, dtype=param.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for param, orig in originals:
                param.copy_(orig)


def save_edited_checkpoint(
    model: nn.Module,
    dst_path: str | Path,
    *,
    src_path: Optional[str | Path] = None,
) -> Path:
    """Export an AstrAI checkpoint directory plus tokenizer/generation metadata."""
    target = Path(dst_path)
    target.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Model must expose .config for checkpoint export")
    save_model(
        cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
        {k: v.detach().cpu() for k, v in model.state_dict().items()},
        str(target),
    )
    if src_path is not None:
        source = Path(src_path)
        if source.resolve() != target.resolve():
            if (source / "tokenizer.json").is_file():
                AutoTokenizer.from_pretrained(source).save_pretrained(target)
            for name in ("generation_config.json", "chat_template.jinja"):
                if (source / name).is_file():
                    shutil.copy2(source / name, target / name)
    return target


@dataclass
class WeightEdit:
    """Reversible parameter-delta bundle with patch, apply, and export helpers."""

    deltas: Dict[str, Tensor]
    method: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def norms(self) -> Dict[str, float]:
        return {name: float(d.float().norm().item()) for name, d in self.deltas.items()}

    def patch(self, model: nn.Module):
        """Context manager applying this edit temporarily with bit-exact restore."""
        return patch_weights(model, self.deltas)

    def apply(self, model: nn.Module) -> None:
        """Permanently apply this edit in-place."""
        with torch.no_grad():
            for name, delta in self.deltas.items():
                param = _resolve_param(model, name)
                if delta.shape != param.shape:
                    raise ValueError(
                        f"Delta shape {tuple(delta.shape)} != param {name!r} {tuple(param.shape)}"
                    )
                param.add_(delta.to(device=param.device, dtype=param.dtype))

    def save(
        self,
        model: nn.Module,
        dst_path: str | Path,
        *,
        src_path: Optional[str | Path] = None,
    ) -> Path:
        """Export an edited checkpoint without mutating ``model`` permanently."""
        with self.patch(model):
            return save_edited_checkpoint(model, dst_path, src_path=src_path)


class BaseEditor(ABC):
    """Strategy interface for targeted weight editing algorithms."""

    @abstractmethod
    def compute(
        self, model: nn.Module, input_ids: Tensor, objective: LogitObjective
    ) -> WeightEdit:
        """Compute parameter deltas for ``objective`` on ``input_ids``."""


class EditorFactory(BaseFactory[BaseEditor]):
    """Registry of weight editing strategies (``neuron``, ``rank1``, ``rome``, ``alphaedit``, ``grad``)."""


@EditorFactory.register("neuron")
class NeuronEditor(BaseEditor):
    """Direct column surgery (``suppress`` / ``amplify`` / ``steer``) on ``mlp.down``."""

    def __init__(
        self,
        layers: Sequence[int] = (),
        *,
        neurons: Optional[Sequence[Tuple[int, int]]] = None,
        neuron_mode: str = "steer",
        top_k_neurons: int = 8,
        scale: float = 0.0,
        alpha: float = 0.2,
        ig_steps: int = 8,
        expert: Optional[str] = None,
    ) -> None:
        if neuron_mode not in ("suppress", "amplify", "steer"):
            raise ValueError(f"Unsupported neuron_mode {neuron_mode!r}")
        if neurons is None and not layers:
            raise ValueError("NeuronEditor requires either neurons or layers")
        self.layers = list(layers)
        self.neurons = list(neurons) if neurons is not None else None
        self.neuron_mode = neuron_mode
        self.top_k_neurons = top_k_neurons
        self.scale = scale
        self.alpha = alpha
        self.ig_steps = ig_steps
        self.expert = expert

    def compute(
        self, model: nn.Module, input_ids: Tensor, objective: LogitObjective
    ) -> WeightEdit:
        chosen = self.neurons
        if chosen is None:
            found = knowledge_neurons(
                model,
                input_ids,
                objective,
                layers=self.layers,
                steps=self.ig_steps,
                top_k=self.top_k_neurons,
                expert=self.expert,
            )
            chosen = [(n.layer, n.neuron) for n in found]
        if not chosen:
            raise ValueError("No target neurons selected for editing")

        steer_dir: Optional[Tensor] = None
        if self.neuron_mode == "steer":
            w_u = model.lm_head.weight.detach().float()
            direction = w_u[objective.target_id]
            if objective.contrast_id is not None:
                direction = direction - w_u[objective.contrast_id]
            steer_dir = direction / direction.norm().clamp(min=1e-12)

        decoder_layers = resolve_decoder_layers(model)
        deltas: Dict[str, Tensor] = {}
        for raw_layer, n_idx in chosen:
            lid = resolve_layer_indices(model, [raw_layer])[0]
            down = resolve_mlp_down(decoder_layers[lid], expert=self.expert)
            pname = resolve_parameter_name(model, down, "weight")
            weight = down.weight.detach()
            if not (0 <= n_idx < weight.shape[1]):
                raise IndexError(f"Neuron {n_idx} out of range (dim={weight.shape[1]})")
            deltas.setdefault(pname, torch.zeros_like(weight))
            if self.neuron_mode in ("suppress", "amplify"):
                col = weight[:, n_idx].float()
                deltas[pname][:, n_idx] += ((self.scale - 1.0) * col).to(weight.dtype)
            else:
                assert steer_dir is not None
                col_norm = max(float(weight[:, n_idx].float().norm().item()), 1.0)
                deltas[pname][:, n_idx] += (
                    steer_dir.to(weight.device) * (self.alpha * col_norm)
                ).to(weight.dtype)

        return WeightEdit(
            deltas=deltas,
            method=f"neuron:{self.neuron_mode}",
            metadata={"neurons": chosen, "scale": self.scale, "alpha": self.alpha},
        )


@EditorFactory.register("rank1")
class Rank1Editor(BaseEditor):
    """Closed-form rank-1 ``mlp.down`` editor supporting unconstrained, ROME, and AlphaEdit."""

    _default_projection: str = "rank1"

    def __init__(
        self,
        layers: Sequence[int],
        *,
        projection: Optional[str] = None,
        key_spaces: Optional[Mapping[int, KeySpace]] = None,
        v_lr: float = 0.1,
        v_steps: int = 25,
        delta_weight_decay: float = 1e-2,
        norm_clamp: float = 2.0,
        ridge: float = 1e-2,
        kl_anchor_ids: Optional[Tensor] = None,
        kl_weight: float = 0.05,
        expert: Optional[str] = None,
    ) -> None:
        resolved_proj = projection or self._default_projection
        if not layers:
            raise ValueError("Rank1Editor requires non-empty layers")
        if resolved_proj not in ("rank1", "rome", "alphaedit"):
            raise ValueError(f"Unsupported projection {resolved_proj!r}")
        if v_steps <= 0:
            raise ValueError(f"v_steps must be positive, got {v_steps}")
        self.layers = list(layers)
        self.projection = resolved_proj
        self.key_spaces = key_spaces
        self.v_lr = v_lr
        self.v_steps = v_steps
        self.delta_weight_decay = delta_weight_decay
        self.norm_clamp = norm_clamp
        self.ridge = ridge
        self.kl_anchor_ids = kl_anchor_ids
        self.kl_weight = kl_weight
        self.expert = expert

    def _optimize_delta_v(
        self,
        model: nn.Module,
        sliced_ids: Tensor,
        local_obj: LogitObjective,
        pos: int,
        anchor_layer: int,
    ) -> Tuple[Tensor, float]:
        down = resolve_mlp_down(
            resolve_decoder_layers(model)[anchor_layer], expert=self.expert
        )
        device = sliced_ids.device
        base_v: List[Tensor] = []
        anchor_batch: Optional[Tensor] = None
        anchor_ref_lp: Optional[Tensor] = None

        with HookSession(model) as s0:
            s0.post_hook(
                down, lambda _m, _i, out: base_v.append(out[0, pos].detach().float())
            )
            model(sliced_ids)
            if self.kl_anchor_ids is not None and self.kl_weight > 0.0:
                anchor_batch = ensure_batch_ids(self.kl_anchor_ids, device)
                anchor_ref_lp = F.log_softmax(
                    model(anchor_batch)["logits"][0, -1].float(), dim=-1
                )

        max_norm = self.norm_clamp * max(float(base_v[0].norm().item()), 1.0)
        delta_v = torch.zeros_like(base_v[0], device=device, requires_grad=True)
        opt = torch.optim.Adam([delta_v], lr=self.v_lr)
        final_obj = 0.0

        with HookSession(model, enable_grad=True) as s1:

            def _inject(_m, _i, out):
                patched = out.clone()
                patched[0, pos] = out[0, pos] + delta_v.to(out.dtype)
                return patched

            s1.post_hook(down, _inject)
            for _ in range(self.v_steps):
                opt.zero_grad()
                score = local_obj.compute(model(sliced_ids)["logits"])
                final_obj = float(score.detach().item())
                loss = -score + self.delta_weight_decay * delta_v.pow(2).sum()
                if anchor_batch is not None and anchor_ref_lp is not None:
                    cur_lp = F.log_softmax(
                        model(anchor_batch)["logits"][0, -1].float(), dim=-1
                    )
                    loss = loss + self.kl_weight * F.kl_div(
                        cur_lp, anchor_ref_lp, reduction="sum", log_target=True
                    )
                loss.backward()
                opt.step()
                with torch.no_grad():
                    cur_norm = float(delta_v.norm().item())
                    if cur_norm > max_norm:
                        delta_v.mul_(max_norm / cur_norm)

        return delta_v.detach(), final_obj

    def compute(
        self, model: nn.Module, input_ids: Tensor, objective: LogitObjective
    ) -> WeightEdit:
        device = model_device(model)
        sliced_ids, local_obj, pos = objective.slice_inputs(input_ids, device)
        target_layers = sorted(resolve_layer_indices(model, self.layers))
        decoder_layers = resolve_decoder_layers(model)

        delta_v, opt_obj = self._optimize_delta_v(
            model, sliced_ids, local_obj, pos, target_layers[-1]
        )
        per_layer_r = delta_v / float(len(target_layers))
        deltas: Dict[str, Tensor] = {}

        for lid in target_layers:
            down = resolve_mlp_down(decoder_layers[lid], expert=self.expert)
            pname = resolve_parameter_name(model, down, "weight")
            param = down.weight
            captured_k: List[Tensor] = []

            with patch_weights(model, deltas), HookSession(model) as s_k:
                s_k.pre_hook(
                    down,
                    lambda _m, inp: captured_k.append(inp[0][0, pos].detach().float()),
                )
                model(sliced_ids)

            k_star = captured_k[0]
            space = self.key_spaces.get(lid) if self.key_spaces is not None else None
            if self.projection == "alphaedit" and space is not None:
                u = space.project_null(k_star)
                denom = float(torch.dot(u, k_star).item()) + self.ridge
            elif self.projection == "rome" and space is not None:
                u = space.solve_rome(k_star, ridge=self.ridge)
                denom = float(torch.dot(u, k_star).item())
                denom = denom if abs(denom) >= 1e-12 else 1e-12
            else:
                u = k_star
                denom = float(torch.dot(k_star, k_star).item()) + self.ridge

            deltas[pname] = (torch.outer(per_layer_r, u) / denom).to(
                device=param.device, dtype=param.dtype
            )

        effective_method = (
            self.projection
            if (self.key_spaces is not None and self.projection != "rank1")
            else "rank1"
        )
        return WeightEdit(
            deltas=deltas,
            method=effective_method,
            metadata={
                "layers": target_layers,
                "delta_v_norm": float(delta_v.norm().item()),
                "optimized_objective": opt_obj,
            },
        )


@EditorFactory.register("rome")
class RomeEditor(Rank1Editor):
    """Covariance-weighted ROME rank-1 editor."""

    _default_projection: str = "rome"


@EditorFactory.register("alphaedit")
class AlphaEditEditor(Rank1Editor):
    """Null-space projected AlphaEdit rank-1 editor."""

    _default_projection: str = "alphaedit"


@EditorFactory.register("grad")
class GradientEditor(BaseEditor):
    """Localized first-order gradient ascent edit with optional SVD rank / null-space."""

    def __init__(
        self,
        param_names: Sequence[str],
        *,
        lr: float = 1e-3,
        rank: Optional[int] = None,
        null_spaces: Optional[Mapping[str, KeySpace]] = None,
    ) -> None:
        if not param_names:
            raise ValueError("GradientEditor requires non-empty param_names")
        self.param_names = list(param_names)
        self.lr = lr
        self.rank = rank
        self.null_spaces = null_spaces

    def compute(
        self, model: nn.Module, input_ids: Tensor, objective: LogitObjective
    ) -> WeightEdit:
        sliced_ids, local_obj, _ = objective.slice_inputs(
            input_ids, model_device(model)
        )
        allowed = set(self.param_names)
        for name in allowed:
            _resolve_param(model, name)

        deltas: Dict[str, Tensor] = {}
        with HookSession(model, enable_grad=True, grad_params=lambda n: n in allowed):
            score = local_obj.compute(model(sliced_ids)["logits"])
            obj_before = float(score.detach().item())
            score.backward()

            for name in self.param_names:
                param = _resolve_param(model, name)
                if param.grad is None:
                    continue
                g = param.grad.detach().float()
                if (
                    self.null_spaces is not None
                    and name in self.null_spaces
                    and g.ndim == 2
                ):
                    g = self.null_spaces[name].project_null(g)
                if self.rank is not None and self.rank > 0 and g.ndim == 2:
                    u, s, vh = torch.linalg.svd(g, full_matrices=False)
                    r = min(self.rank, s.shape[0])
                    g = (u[:, :r] * s[:r]) @ vh[:r, :]
                deltas[name] = (self.lr * g).to(device=param.device, dtype=param.dtype)

        return WeightEdit(
            deltas=deltas,
            method="grad",
            metadata={"lr": self.lr, "rank": self.rank, "objective_before": obj_before},
        )
