"""Role-based parameter partitioning for matrix + scalar composite optimizers."""

from dataclasses import dataclass
from typing import Any, Dict, List, Set

from torch import Tensor, nn

from astrai.model.components.embedding import Embedding
from astrai.model.components.linear import Linear
from astrai.model.components.lora import LoRALinear
from astrai.model.components.norm import RMSNorm


@dataclass
class ParameterGroups:
    """Disjoint partition of trainable parameters by structural role."""

    matrix: List[Tensor]
    decay: List[Tensor]
    no_decay: List[Tensor]

    def all_params(self) -> List[Tensor]:
        return [*self.matrix, *self.decay, *self.no_decay]

    def scalar_groups(self, weight_decay: float) -> List[Dict[str, Any]]:
        """Build non-empty scalar optimizer param groups (with / without decay)."""
        groups: List[Dict[str, Any]] = []
        if self.decay:
            groups.append({"params": self.decay, "weight_decay": weight_decay})
        if self.no_decay:
            groups.append({"params": self.no_decay, "weight_decay": 0.0})
        return groups


def partition_parameters(
    model: nn.Module,
    *,
    include_other_2d_in_matrix: bool = False,
) -> ParameterGroups:
    """Partition trainable parameters into matrix, decay, and no-decay buckets.

    - ``matrix``: internal 2D Linear weights (and, when
      ``include_other_2d_in_matrix=True``, any other non-embed/lm_head/norm/bias
      parameters with ``ndim >= 2``, matching Muon's grouping).
    - ``no_decay``: embeddings, norms, biases, ``lm_head``, LoRA adapters, and
      1D parameters.
    - ``decay``: remaining trainable multi-dimensional parameters.
    """
    matrix_ids: Set[int] = set()
    no_decay_ids: Set[int] = set()

    for module_name, module in model.named_modules():
        if isinstance(
            module, (LoRALinear, Embedding, nn.Embedding, RMSNorm, nn.LayerNorm)
        ):
            for param in module.parameters(recurse=False):
                if param.requires_grad:
                    no_decay_ids.add(id(param))
            continue

        if not isinstance(module, (Linear, nn.Linear)):
            continue

        if module.bias is not None and module.bias.requires_grad:
            no_decay_ids.add(id(module.bias))
        if not module.weight.requires_grad:
            continue
        if module_name.rsplit(".", 1)[-1] == "lm_head":
            no_decay_ids.add(id(module.weight))
        elif module.weight.ndim == 2 and (
            isinstance(module, Linear) or include_other_2d_in_matrix
        ):
            matrix_ids.add(id(module.weight))

    name_of = {id(param): name for name, param in model.named_parameters()}
    matrix: List[Tensor] = []
    decay: List[Tensor] = []
    no_decay: List[Tensor] = []
    seen: Set[int] = set()

    for param in model.parameters():
        param_id = id(param)
        if not param.requires_grad or param_id in seen:
            continue
        seen.add(param_id)
        if param_id in no_decay_ids or param.ndim <= 1:
            no_decay.append(param)
        elif param_id in matrix_ids:
            matrix.append(param)
        elif include_other_2d_in_matrix:
            name = name_of.get(param_id, "")
            if any(tok in name for tok in ("norm", "bias", "embed", "lm_head")):
                no_decay.append(param)
            else:
                matrix.append(param)
        else:
            decay.append(param)

    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    grouped_ids = {id(param) for param in [*matrix, *decay, *no_decay]}
    if grouped_ids != trainable_ids:
        missing = len(trainable_ids - grouped_ids)
        extra = len(grouped_ids - trainable_ids)
        raise RuntimeError(
            f"Optimizer parameter partition is incomplete: missing={missing}, extra={extra}"
        )

    return ParameterGroups(matrix=matrix, decay=decay, no_decay=no_decay)
