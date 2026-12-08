"""Vision transformer encoder blocks and VisionTower."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.backend import apply_rotary_emb, attention
from astrai.factory import BaseFactory
from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.components.vision.connector import DeepStack, Projector
from astrai.model.components.vision.patch import (
    PatchEmbed,
    SpatialMerge,
    VisionRotaryEmbedding,
    activation,
)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, activation_name: str = "gelu"):
        super().__init__()
        self.fc1 = Linear(dim, hidden)
        self.fc2 = Linear(hidden, dim)
        self.act = activation(activation_name)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class VisionAttention(nn.Module):
    """Bidirectional multi-head attention over packed image tokens.

    ``window`` is a *spatial* window edge in patches: a token sees the
    ``(2 * window - 1)`` square neighbourhood around its own patch, inside its
    own frame. Frames are independent because the temporal axis is mixed by the
    full-attention blocks, which is the alternation Qwen2.5-VL trains with. A
    windowed layer therefore builds an exact 2-D band mask and runs one eager
    call per frame; a fused kernel for it is future work, not a different
    semantic.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        norm_eps: float = 1e-6,
        window: Optional[int] = None,
        bias: bool = True,
    ):
        super().__init__()
        if dim % n_heads:
            raise ValueError("vision dim must divide by the head count")
        if window is not None and window < 1:
            raise ValueError("vision window must be positive")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window = window
        self.qkv = Linear(dim, 3 * dim, bias=bias)
        self.o_proj = Linear(dim, dim, bias=bias)

    def _rotated(self, q: Tensor, k: Tensor, rotary: Tensor, tokens: int):
        rotated = rotary.size(-2) * 2
        if rotated != self.head_dim:
            raise ValueError(
                f"vision rotary covers {rotated} dims but the head is "
                f"{self.head_dim} wide"
            )
        # One batch row of packed tokens: the rotary pair axis matches the head
        # width, so the shared rotation operator applies unchanged.
        return apply_rotary_emb(q[None], rotary[None])[0], apply_rotary_emb(
            k[None], rotary[None]
        )[0]

    def _windowed(self, q: Tensor, k: Tensor, v: Tensor, grid_thw: Tensor) -> Tensor:
        """Exact spatial window, one frame at a time."""
        if grid_thw is None:
            raise ValueError("a windowed vision layer needs grid_thw")
        edge = self.window - 1
        pieces: List[Tensor] = []
        cursor = 0
        for time, height, width in grid_thw.tolist():
            rows = torch.arange(height, device=q.device).repeat_interleave(width)
            cols = torch.arange(width, device=q.device).repeat(height)
            visible = ((rows[:, None] - rows[None, :]).abs() <= edge) & (
                (cols[:, None] - cols[None, :]).abs() <= edge
            )
            span = int(height) * int(width)
            for _ in range(int(time)):
                piece = slice(cursor, cursor + span)
                pieces.append(
                    F.scaled_dot_product_attention(
                        q[piece].transpose(0, 1)[None],
                        k[piece].transpose(0, 1)[None],
                        v[piece].transpose(0, 1)[None],
                        attn_mask=visible[None, None],
                        scale=self.head_dim**-0.5,
                    )[0].transpose(0, 1)
                )
                cursor += span
        return torch.cat(pieces, dim=0)

    def forward(
        self,
        x: Tensor,
        rotary: Optional[Tensor] = None,
        grid_thw: Optional[Tensor] = None,
    ) -> Tensor:
        tokens, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=-1)
        q = q.view(tokens, self.n_heads, self.head_dim)
        k = k.view(tokens, self.n_heads, self.head_dim)
        v = v.view(tokens, self.n_heads, self.head_dim)
        if rotary is not None:
            q, k = self._rotated(q, k, rotary, tokens)
        if self.window is not None:
            out = self._windowed(q, k, v, grid_thw)
        else:
            if grid_thw is not None:
                cu_seqlens = F.pad(
                    torch.cumsum(
                        grid_thw.prod(dim=-1).to(device=q.device),
                        dim=0,
                        dtype=torch.int32,
                    ),
                    (1, 0),
                )
                out = attention(q, k, v, cu_seqlens_q=cu_seqlens, is_causal=False)
            else:
                out = attention(q[None], k[None], v[None], is_causal=False)
        return self.o_proj(out.reshape(tokens, dim))


class VisionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        intermediate_size: int,
        norm_eps: float = 1e-6,
        activation_name: str = "gelu",
        window: Optional[int] = None,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim, norm_eps)
        self.attn = VisionAttention(dim, n_heads, norm_eps, window)
        self.norm2 = RMSNorm(dim, norm_eps)
        self.mlp = MLP(dim, intermediate_size, activation_name)

    def forward(
        self,
        x: Tensor,
        rotary: Optional[Tensor] = None,
        grid_thw: Optional[Tensor] = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), rotary, grid_thw)
        return x + self.mlp(self.norm2(x))


class VisionTower(nn.Module):
    """Patch embed → ViT blocks → spatial merge.

    ``fullatt_layers`` selects which blocks keep a global window; the rest use
    ``window_size`` when it is set. That alternation is what lets a high
    resolution image stay cheap without losing long-range context.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(
            config.hidden_size,
            config.patch_size,
            config.temporal_patch_size,
        )
        self.rotary = VisionRotaryEmbedding(config.hidden_size // config.num_heads)
        self.blocks = nn.ModuleList(
            VisionBlock(
                config.hidden_size,
                config.num_heads,
                config.intermediate_size,
                config.norm_eps,
                config.activation,
                window=None
                if config.fullatt_layers is None or index in config.fullatt_layers
                else config.window_size,
            )
            for index in range(config.num_hidden_layers)
        )
        self.merge = SpatialMerge(config.spatial_merge_size)
        self.merges = config.spatial_merge_size

    def forward(
        self,
        pixel_values: Tensor,
        grid_thw: Tensor,
        deep_stack: Optional[List[int]] = None,
    ):
        """Returns ``(merged tokens, deep-stack features)``.

        ``deep_stack`` names the block indices whose output is kept for the
        decoder. Features are merged like the final output, because a decoder
        layer adds them to language tokens and never to raw patches.
        """
        hidden = self.patch_embed(pixel_values)
        rotary = self.rotary(grid_thw, hidden.device)
        if rotary.size(0) != hidden.size(0):
            raise ValueError(
                f"grid_thw describes {rotary.size(0)} patches but "
                f"{hidden.size(0)} arrived"
            )
        collected: List[Tensor] = []
        for index, block in enumerate(self.blocks):
            hidden = block(hidden, rotary, grid_thw)
            if deep_stack and index in deep_stack:
                collected.append(self.merge(hidden, grid_thw))
        return self.merge(hidden, grid_thw), collected


class VisionFactory(BaseFactory[nn.Module]):
    """Registry for alternate vision towers."""


__all__ = [
    "MLP",
    "VisionAttention",
    "VisionBlock",
    "VisionFactory",
    "VisionTower",
]
