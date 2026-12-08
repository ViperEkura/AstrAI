"""MLA decode-preparation CUDA kernel wrapper over ``torch.ops.astrai``."""

from typing import Tuple

import torch

from astrai.extension.runtime.loader import require_op

_mla_absorb_step_op = require_op("mla", "mla_absorb_step")


def mla_absorb_step(
    q_nope: torch.Tensor,
    w_uk: torch.Tensor,
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    c_kv: torch.Tensor,
    cos_sin: torch.Tensor,
    scale: float,
    rope_dim: int,
) -> Tuple:
    """Absorb, rotate and assemble one decode token."""
    return _mla_absorb_step_op(
        q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale, rope_dim
    )


__all__ = ["mla_absorb_step"]
