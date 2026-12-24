"""Core objectives, unified HookSession, and AstrAI model-structure adapters."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.model.components.mlp import MLP, DeepSeekMoE

ObjectiveKind = Literal["logit", "margin", "log_prob"]


@dataclass(frozen=True)
class LogitObjective:
    """Scalar objective evaluated on a single sequence position's logits."""

    target_id: int
    step: int = -1
    contrast_id: Optional[int] = None
    kind: ObjectiveKind = "logit"

    def __post_init__(self) -> None:
        if self.kind not in ("logit", "margin", "log_prob"):
            raise ValueError(f"Unsupported objective kind {self.kind!r}")
        if self.kind == "margin" and self.contrast_id is None:
            raise ValueError("kind='margin' requires contrast_id")

    def resolve_step(self, seq_len: int) -> int:
        idx = self.step if self.step >= 0 else seq_len + self.step
        if not (0 <= idx < seq_len):
            raise IndexError(f"Step {self.step} out of range for seq_len={seq_len}")
        return idx

    def slice_inputs(
        self, input_ids: Tensor, device: torch.device
    ) -> Tuple[Tensor, "LogitObjective", int]:
        """Normalize ``input_ids`` onto ``device`` and slice causally through ``step``."""
        ids = ensure_batch_ids(input_ids, device)
        pos = self.resolve_step(ids.shape[1])
        local = LogitObjective(
            target_id=self.target_id,
            step=pos,
            contrast_id=self.contrast_id,
            kind=self.kind,
        )
        return ids[:, : pos + 1], local, pos

    def compute(self, logits: Tensor) -> Tensor:
        """Evaluate scalar objective in FP32 for numerical stability."""
        if logits.ndim == 3:
            if logits.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got {tuple(logits.shape)}")
            row = logits[0, self.resolve_step(logits.shape[1])].float()
        elif logits.ndim == 2:
            row = logits[self.resolve_step(logits.shape[0])].float()
        elif logits.ndim == 1:
            row = logits.float()
        else:
            raise ValueError(f"Expected 1D/2D/3D logits, got {tuple(logits.shape)}")

        vocab = row.shape[-1]
        if not (0 <= self.target_id < vocab):
            raise IndexError(f"target_id {self.target_id} out of range (vocab={vocab})")
        if self.contrast_id is not None and not (0 <= self.contrast_id < vocab):
            raise IndexError(
                f"contrast_id {self.contrast_id} out of range (vocab={vocab})"
            )

        if self.kind == "logit":
            return row[self.target_id]
        if self.kind == "margin":
            assert self.contrast_id is not None
            return row[self.target_id] - row[self.contrast_id]
        return F.log_softmax(row, dim=-1)[self.target_id]


@dataclass
class RecordedActivations:
    """Container populated by :meth:`HookSession.record`."""

    embed: Optional[Tensor] = None
    attn: Dict[int, Tensor] = field(default_factory=dict)
    mlp: Dict[int, Tensor] = field(default_factory=dict)
    block: Dict[int, Tensor] = field(default_factory=dict)
    mlp_keys: Dict[int, Tensor] = field(default_factory=dict)


class HookSession:
    """Unified context manager for eval/grad state and forward hook lifecycle."""

    def __init__(
        self,
        model: nn.Module,
        *,
        enable_grad: bool = False,
        grad_params: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self.model = model
        self.enable_grad = enable_grad
        self.grad_params = grad_params
        self._handles: List[Any] = []
        self._was_training = False
        self._saved_flags: Optional[Dict[str, bool]] = None
        self._grad_ctx: Any = None

    def __enter__(self) -> "HookSession":
        self._was_training = self.model.training
        self.model.eval()
        if self.enable_grad or self.grad_params is not None:
            self._saved_flags = {
                name: p.requires_grad for name, p in self.model.named_parameters()
            }
            self.model.zero_grad(set_to_none=True)
            for name, p in self.model.named_parameters():
                p.requires_grad_(
                    bool(self.grad_params(name))
                    if self.grad_params is not None
                    else False
                )
        self._grad_ctx = torch.enable_grad() if self.enable_grad else torch.no_grad()
        self._grad_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._grad_ctx is not None:
            self._grad_ctx.__exit__(exc_type, exc_val, exc_tb)
            self._grad_ctx = None
        if self._saved_flags is not None:
            self.model.zero_grad(set_to_none=True)
            for name, p in self.model.named_parameters():
                p.requires_grad_(self._saved_flags[name])
            self._saved_flags = None
        if self._was_training:
            self.model.train()
        return False

    def pre_hook(self, module: nn.Module, fn: Callable) -> None:
        self._handles.append(module.register_forward_pre_hook(fn))

    def post_hook(self, module: nn.Module, fn: Callable) -> None:
        self._handles.append(module.register_forward_hook(fn))

    def enable_stream_grad(self) -> None:
        """Enable activation autograd from ``embed_tokens`` with zero weight grads."""
        self.post_hook(
            self.model.model.embed_tokens,
            lambda _m, _i, out: extract_hidden(out).detach().requires_grad_(True),
        )

    def record(
        self,
        layers: Optional[Sequence[int]] = None,
        *,
        positions: Optional[Sequence[int]] = None,
        embed: bool = False,
        attn: bool = False,
        mlp: bool = False,
        block: bool = False,
        mlp_keys: bool = False,
        expert: Optional[str] = None,
        detach: bool = True,
        to_cpu: bool = False,
    ) -> RecordedActivations:
        """Register hooks to populate and return a :class:`RecordedActivations`."""
        rec = RecordedActivations()
        pos_list = list(positions) if positions is not None else None
        decoder_layers = resolve_decoder_layers(self.model)

        def _snap(t: Tensor) -> Tensor:
            out = t
            if pos_list is not None and out.ndim == 3:
                idx = torch.as_tensor(pos_list, dtype=torch.long, device=out.device)
                out = out.index_select(1, idx)
            if detach:
                out = out.detach()
            return out.cpu() if to_cpu else out

        if embed:

            def _on_embed(_m, _i, out):
                rec.embed = _snap(extract_hidden(out))

            self.post_hook(self.model.model.embed_tokens, _on_embed)

        for layer_idx in resolve_layer_indices(self.model, layers):
            layer = decoder_layers[layer_idx]
            if attn:
                self.post_hook(
                    layer.attention,
                    lambda _m, _i, out, i=layer_idx: rec.attn.__setitem__(
                        i, _snap(extract_hidden(out))
                    ),
                )
            if mlp:
                self.post_hook(
                    layer.mlp,
                    lambda _m, _i, out, i=layer_idx: rec.mlp.__setitem__(
                        i, _snap(extract_hidden(out))
                    ),
                )
            if block:
                self.post_hook(
                    layer,
                    lambda _m, _i, out, i=layer_idx: rec.block.__setitem__(
                        i, _snap(extract_hidden(out))
                    ),
                )
            if mlp_keys:
                down = resolve_mlp_down(layer, expert=expert)
                self.pre_hook(
                    down,
                    lambda _m, inp, i=layer_idx: rec.mlp_keys.__setitem__(
                        i, _snap(inp[0])
                    ),
                )
        return rec


def model_device(model: nn.Module) -> torch.device:
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def ensure_batch_ids(input_ids: Tensor, device: torch.device) -> Tensor:
    ids = input_ids.to(device=device, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError(
            f"Expected [seq] or [1, seq] input_ids, got {tuple(ids.shape)}"
        )
    return ids


def extract_hidden(output: Any) -> Tensor:
    if isinstance(output, dict):
        return output["hidden_states"]
    if isinstance(output, Tensor):
        return output
    raise TypeError(f"Unsupported module output type: {type(output).__name__}")


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError("Expected AutoRegressiveLM with model.model.layers")
    return layers


def resolve_layer_indices(
    model: nn.Module, layers: Optional[Sequence[int]] = None
) -> List[int]:
    n = len(resolve_decoder_layers(model))
    if layers is None:
        return list(range(n))
    out: List[int] = []
    for idx in layers:
        norm = idx if idx >= 0 else n + idx
        if not (0 <= norm < n):
            raise IndexError(f"Layer {idx} out of range (num_layers={n})")
        if norm not in out:
            out.append(norm)
    return out


def resolve_mlp_down(layer: nn.Module, *, expert: Optional[str] = None) -> nn.Module:
    """Resolve ``down`` Linear for dense :class:`MLP` or :class:`DeepSeekMoE`."""
    mlp = getattr(layer, "mlp", None)
    if isinstance(mlp, MLP):
        if expert is not None:
            raise ValueError(f"expert={expert!r} is only valid for MoE layers")
        return mlp.down
    if isinstance(mlp, DeepSeekMoE):
        if not expert:
            raise ValueError(
                "MoE layer requires explicit expert selector ('shared:<idx>' or 'routed:<idx>')"
            )
        kind, sep, raw = expert.partition(":")
        if not sep or not raw.isdigit() or kind not in ("shared", "routed"):
            raise ValueError(f"Invalid expert selector {expert!r}")
        pool = mlp.shared_experts if kind == "shared" else mlp.routed_experts
        idx = int(raw)
        if not (0 <= idx < len(pool)):
            raise IndexError(f"Expert index {idx} out of range (count={len(pool)})")
        return pool[idx].down
    raise TypeError(f"Unsupported MLP type: {type(mlp).__name__}")


def resolve_module_by_spec(
    model: nn.Module,
    layer_idx: int,
    component: str,
    *,
    expert: Optional[str] = None,
) -> nn.Module:
    layer = resolve_decoder_layers(model)[resolve_layer_indices(model, [layer_idx])[0]]
    table = {
        "block": lambda: layer,
        "attn": lambda: layer.attention,
        "attn.o_proj": lambda: layer.attention.o_proj,
        "mlp": lambda: layer.mlp,
        "mlp.down": lambda: resolve_mlp_down(layer, expert=expert),
    }
    if component not in table:
        raise ValueError(
            f"Unknown component {component!r}; expected one of {list(table)}"
        )
    return table[component]()


def resolve_parameter_name(
    model: nn.Module, module: nn.Module, attr: str = "weight"
) -> str:
    target = getattr(module, attr, None)
    if not isinstance(target, nn.Parameter):
        raise ValueError(f"{type(module).__name__} has no Parameter {attr!r}")
    tid = id(target)
    for name, param in model.named_parameters():
        if id(param) == tid:
            return name
    raise KeyError(f"Parameter {attr!r} not registered in model")


def final_rmsnorm_scale(model: nn.Module, pre_norm_hidden: Tensor) -> Tensor:
    """Linearized RMSNorm scale in FP32 preserving exact residual additivity."""
    norm = model.model.norm
    eps = getattr(norm, "norm_eps", getattr(norm, "eps", 1e-6))
    h = pre_norm_hidden.float()
    return torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps) * norm.weight.float()


def project_to_logits(
    model: nn.Module,
    hidden: Tensor,
    *,
    apply_norm: bool = True,
    token_ids: Optional[Sequence[int]] = None,
) -> Tensor:
    """Project hidden states to full or subset vocabulary logits in FP32."""
    h = model.model.norm(hidden) if apply_norm else hidden
    w = model.lm_head.weight
    b = getattr(model.lm_head, "bias", None)
    if token_ids is not None:
        idx = torch.as_tensor(list(token_ids), dtype=torch.long, device=w.device)
        return F.linear(
            h.float(),
            w.index_select(0, idx).float(),
            b.index_select(0, idx).float() if b is not None else None,
        )
    return F.linear(h.float(), w.float(), b.float() if b is not None else None)
