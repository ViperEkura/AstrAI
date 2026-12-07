"""MLA decode-preparation CUDA kernel wrapper.

The absorbed decode step needs three things before it can attend: the query
absorbed through ``W_UK``, both rotary slices rotated, and the ``[c_kv |
rope(k_rope)]`` row the cache stores. Done with torch each is its own launch on a
single token, and the absorption insists on an fp32 copy of ``W_UK`` — 103-123 us
against a ~5 us bandwidth floor. The kernel does all three in one launch.

Raises ``RuntimeError`` when the kernel is not built; callers fall back to the
torch path.
"""

from typing import Tuple

import torch

from astrai.extension.runtime.loader import get_module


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
    """Absorb, rotate and assemble one decode token.

    Args:
        q_nope: ``[B, H, nope]``, the non-rotary query.
        w_uk: ``[H, nope, lora]``, the key-up half of ``kv_b_proj``.
        q_rope: ``[B, H, rope]``, the rotary half of the query.
        k_rope: ``[B, rope]``, the one rotary key every head shares.
        c_kv: ``[B, lora]``, the normalized latent.
        cos_sin: ``[B, rope/2, 2]`` fp32, the current position's table.
        scale: the attention scale, ``1/sqrt(qk head dim)``.
        rope_dim: the rotary width, checked against ``q_rope``.

    Returns:
        ``(q_absorbed [B, H, lora + rope], latent [B, 1, lora + rope])`` in
        ``q_nope``'s dtype.
    """
    mod = get_module("mla")
    return tuple(
        mod.mla_absorb_step(
            q_nope, w_uk, q_rope, k_rope, c_kv, cos_sin, scale, rope_dim
        )
    )


__all__ = ["mla_absorb_step"]
