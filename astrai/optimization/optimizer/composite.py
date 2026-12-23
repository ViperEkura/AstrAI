"""Composable matrix + scalar optimizer and factory preset registrations."""

from typing import Any, Dict, List, Optional, Tuple, Type

import torch
from torch import nn, optim
from torch.optim import Optimizer

from astrai.optimization.optimizer.factory import OptimizerFactory
from astrai.optimization.optimizer.mano import Mano
from astrai.optimization.optimizer.muon import Muon
from astrai.optimization.optimizer.nadamw import NAdamW
from astrai.optimization.optimizer.nora import Nora
from astrai.optimization.optimizer.partition import partition_parameters

MATRIX_OPTIMIZERS: Dict[str, Type[Optimizer]] = {
    "muon": Muon,
    "mano": Mano,
    "nora": Nora,
}
SCALAR_OPTIMIZERS: Dict[str, Type[Optimizer]] = {
    "adamw": optim.AdamW,
    "nadamw": NAdamW,
}

_FOREIGN_OPTIMIZER_HINTS = {
    frozenset({"muon", "adamw"}): "muon_adamw",
    frozenset({"mano", "adamw"}): "mano_adamw",
    frozenset({"nora", "nadamw"}): "nora_nadamw",
}


def composite_step(
    sub_optimizers: List[Optimizer], closure=None
) -> Optional[torch.Tensor]:
    """Step each child optimizer and evaluate a closure once."""
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    for sub in sub_optimizers:
        sub.step()
    return loss


def composite_zero_grad(
    sub_optimizers: List[Optimizer], set_to_none: bool = True
) -> None:
    for sub in sub_optimizers:
        sub.zero_grad(set_to_none=set_to_none)


def composite_state_dict(
    named_sub_optimizers: Dict[str, Optional[Optimizer]],
) -> Dict[str, Any]:
    """Serialize child optimizers while preserving empty slots."""
    return {
        name: sub.state_dict() if sub is not None else None
        for name, sub in named_sub_optimizers.items()
    }


def refresh_param_groups(sub_optimizers: List[Optional[Optimizer]]) -> List[Dict]:
    """Concatenate parameter groups from each non-empty child optimizer."""
    groups: List[Dict] = []
    for sub in sub_optimizers:
        if sub is not None:
            groups.extend(sub.param_groups)
    return groups


class CompositeOptimizer(Optimizer):
    """Combine named sub-optimizers (e.g. a 2D matrix optimizer + a scalar optimizer).

    Can be constructed directly with any mapping of child optimizers, or via
    :meth:`from_model` to freely pair any matrix optimizer
    (``muon`` / ``mano`` / ``nora``) with any scalar optimizer
    (``adamw`` / ``nadamw``).
    """

    optimizer_name: str = "composite"

    def __init__(
        self,
        sub_optimizers: Dict[str, Optional[Optimizer]],
        *,
        name: str = "composite",
        defaults: Optional[Dict[str, Any]] = None,
    ):
        self.optimizer_name = name
        self._sub_optimizers: Dict[str, Optional[Optimizer]] = dict(sub_optimizers)
        for slot_name, sub in self._sub_optimizers.items():
            setattr(self, slot_name, sub)

        all_params = [
            param
            for sub in self.sub_optimizers
            for group in sub.param_groups
            for param in group["params"]
        ]
        if not all_params:
            raise ValueError(
                "Cannot build an optimizer for a model with no trainable parameters"
            )
        super().__init__(all_params, defaults or {})
        self._refresh_param_groups()

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        matrix: str = "muon",
        scalar: str = "adamw",
        lr: float = 3e-4,
        weight_decay: float = 0.1,
        matrix_kwargs: Optional[Dict[str, Any]] = None,
        scalar_kwargs: Optional[Dict[str, Any]] = None,
    ) -> "CompositeOptimizer":
        """Compose any registered matrix optimizer with any scalar optimizer."""
        if matrix not in MATRIX_OPTIMIZERS:
            raise ValueError(
                f"Unknown matrix optimizer {matrix!r}; choose from {sorted(MATRIX_OPTIMIZERS)}"
            )
        if scalar not in SCALAR_OPTIMIZERS:
            raise ValueError(
                f"Unknown scalar optimizer {scalar!r}; choose from {sorted(SCALAR_OPTIMIZERS)}"
            )
        groups = partition_parameters(
            model, include_other_2d_in_matrix=(matrix == "muon")
        )
        m_kw = {"lr": lr, "weight_decay": weight_decay, **(matrix_kwargs or {})}
        s_kw = {"lr": lr, **(scalar_kwargs or {})}
        if scalar == "adamw":
            s_kw.setdefault("betas", (0.9, 0.95))
            s_kw.setdefault("fused", True)

        matrix_opt = (
            MATRIX_OPTIMIZERS[matrix](groups.matrix, **m_kw) if groups.matrix else None
        )
        scalar_groups = groups.scalar_groups(weight_decay)
        scalar_opt = (
            SCALAR_OPTIMIZERS[scalar](scalar_groups, **s_kw) if scalar_groups else None
        )
        return cls(
            {matrix: matrix_opt, scalar: scalar_opt},
            name=f"{matrix}_{scalar}",
        )

    @property
    def sub_optimizers(self) -> Tuple[Optimizer, ...]:
        return tuple(opt for opt in self._sub_optimizers.values() if opt is not None)

    @property
    def active_sub_optimizer_names(self) -> Tuple[str, ...]:
        return tuple(
            name for name, opt in self._sub_optimizers.items() if opt is not None
        )

    def _refresh_param_groups(self) -> None:
        self.param_groups = refresh_param_groups(list(self._sub_optimizers.values()))

    @torch.no_grad()
    def step(self, closure=None):
        return composite_step(list(self.sub_optimizers), closure)

    def zero_grad(self, set_to_none: bool = True):
        composite_zero_grad(list(self.sub_optimizers), set_to_none)

    def state_dict(self) -> Dict[str, Any]:
        return composite_state_dict(self._sub_optimizers)

    def load_state_dict(self, state_dict: Dict[str, Any]):
        expected = frozenset(self._sub_optimizers)
        incoming = frozenset(state_dict)
        if not expected.issubset(incoming):
            hint = _FOREIGN_OPTIMIZER_HINTS.get(incoming)
            if hint is not None and hint != self.optimizer_name:
                raise ValueError(
                    f"Checkpoint uses {hint} state; select optimizer={hint!r} "
                    "to resume it"
                )
            foreign_keys = {
                key
                for slot_set in _FOREIGN_OPTIMIZER_HINTS
                for key in slot_set
                if key not in expected
            }
            if foreign_keys.intersection(incoming):
                raise ValueError(
                    "Checkpoint uses a different optimizer; select the matching "
                    "--optimizer to resume it"
                )
            raise ValueError(
                f"Checkpoint optimizer state is not compatible with {self.optimizer_name}"
            )

        for name, sub in self._sub_optimizers.items():
            saved = state_dict[name]
            if (sub is None) != (saved is None):
                raise ValueError(
                    f"Checkpoint {name} parameter groups do not match the model"
                )
            if sub is not None:
                sub.load_state_dict(saved)
        self._refresh_param_groups()


@OptimizerFactory.register("composite")
def build_composite(
    model: nn.Module,
    *,
    matrix: str = "muon",
    scalar: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    matrix_kwargs: Optional[Dict[str, Any]] = None,
    scalar_kwargs: Optional[Dict[str, Any]] = None,
) -> CompositeOptimizer:
    """Create a composite optimizer pairing any matrix and scalar optimizer."""
    return CompositeOptimizer.from_model(
        model,
        matrix=matrix,
        scalar=scalar,
        lr=lr,
        weight_decay=weight_decay,
        matrix_kwargs=matrix_kwargs,
        scalar_kwargs=scalar_kwargs,
    )


@OptimizerFactory.register("muon_adamw")
def build_muon_adamw(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adjust_lr_fn: str = "match_rms_adamw",
    reuse_ns_buffers: bool = False,
    use_ns_kernels: bool = False,
    ns_batch_size: int = 4,
    ns_backend: Optional[str] = None,
    batch_ns_updates: Optional[bool] = None,
) -> CompositeOptimizer:
    """Preset pairing Muon (2D matrices) with AdamW (other parameters)."""
    return CompositeOptimizer.from_model(
        model,
        matrix="muon",
        scalar="adamw",
        lr=lr,
        weight_decay=weight_decay,
        matrix_kwargs={
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
            "reuse_ns_buffers": reuse_ns_buffers,
            "use_ns_kernels": use_ns_kernels,
            "ns_batch_size": ns_batch_size,
            "ns_backend": ns_backend,
            "batch_ns_updates": batch_ns_updates,
        },
    )


@OptimizerFactory.register("mano_adamw")
def build_mano_adamw(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    momentum: float = 0.95,
    nesterov: bool = True,
) -> CompositeOptimizer:
    """Preset pairing Mano (internal linear weights) with AdamW (other parameters)."""
    return CompositeOptimizer.from_model(
        model,
        matrix="mano",
        scalar="adamw",
        lr=lr,
        weight_decay=weight_decay,
        matrix_kwargs={"momentum": momentum, "nesterov": nesterov},
    )


@OptimizerFactory.register("nora_nadamw")
def build_nora_nadamw(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    nora_lr: float = 5e-3,
    nora_weight_decay: float = 0.0,
    nora_beta: float = 0.95,
    nora_momentum: float = 0.95,
) -> CompositeOptimizer:
    """Preset pairing Nora (internal linear weights) with NAdamW (other parameters)."""
    return CompositeOptimizer.from_model(
        model,
        matrix="nora",
        scalar="nadamw",
        lr=lr,
        weight_decay=weight_decay,
        matrix_kwargs={
            "lr": nora_lr,
            "weight_decay": nora_weight_decay,
            "beta": nora_beta,
            "momentum": nora_momentum,
        },
    )
