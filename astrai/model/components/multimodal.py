"""Vision-tower operators for multimodal decoders.

These are the pieces a Qwen-VL-style front end needs and a text decoder does not
have: a spatiotemporal patch embedding, a two-axis rotary table, bidirectional
attention over packed images, the spatial merge that turns a ViT grid into
language tokens, and the projector plus deep-stack fusion that lands the result
on the decoder's residual stream.

Layout conventions:

* Images arrive as ``[tokens, channels, time, height, width]`` — one row per
  image so a batch of different resolutions simply concatenates along tokens,
  which is why every operator here is happy with ragged input.
* ``grid_thw`` is ``[images, 3]`` and carries ``(time, height, width)`` in
  *patches* after the patch size has been applied.
* Tokens are ``[tokens, hidden]`` until a merge step reintroduces a grid.

Nothing in this module is causal: an image token sees the whole picture, so the
vision attention path passes ``is_causal=False`` and reuses the dimension-free
attention operator instead of growing a second implementation.
"""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.extension.backend import apply_rotary_emb
from astrai.factory import BaseFactory
from astrai.model.components.initialization import should_initialize
from astrai.model.components.linear import Linear
from astrai.model.components.mla_ops import mla_attention
from astrai.model.components.norm import RMSNorm

VISION_ACTIVATIONS = {
    "gelu": F.gelu,
    "quick_gelu": lambda x: x * torch.sigmoid(1.702 * x),
    "silu": F.silu,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
}


def activation(name: str):
    """Named activation used by the vision MLP."""
    try:
        return VISION_ACTIVATIONS[name]
    except KeyError:
        raise ValueError(
            f"unknown vision activation {name!r}; expected one of "
            f"{sorted(VISION_ACTIVATIONS)}"
        ) from None


class PatchEmbed(nn.Module):
    """Spatiotemporal patch projection.

    A single ``Conv3d`` whose kernel strides over ``(time, height, width)`` in
    one step is exactly the "unfold then linear" form checkpoints store; keeping
    the convolution means padding a still image to the temporal patch size is a
    frame repeat rather than a zero pad, so a single-frame input does not look
    like a half-black video to the first layer.

    Input rows are *already unfolded patches* — one row per patch, with
    ``height == width == patch_size`` and the temporal axis in patch units
    (``temporal_patch_size`` frames per row, or one duplicated frame for a
    still). A raw image is unfolded by the preprocessing pipeline, not here; a
    raw image passed by mistake is rejected instead of being flattened into a
    single wide token.
    """

    def __init__(
        self,
        hidden_size: int,
        patch_size: int,
        temporal_patch_size: int = 1,
        in_channels: int = 3,
        bias: bool = False,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.kernel = (temporal_patch_size, patch_size, patch_size)
        self.proj = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=self.kernel,
            stride=self.kernel,
            bias=bias,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if not should_initialize():
            return
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, pixel_values: Tensor) -> Tensor:
        """``[tokens, C, T, patch, patch]`` patches → ``[tokens, hidden]``."""
        if pixel_values.ndim != 5:
            raise ValueError(
                "patches must be [tokens, channels, time, height, width], got "
                f"{tuple(pixel_values.shape)}"
            )
        height, width = pixel_values.size(-2), pixel_values.size(-1)
        if (height, width) != (self.patch_size, self.patch_size):
            raise ValueError(
                f"each row must be one {self.patch_size}x{self.patch_size} patch, got "
                f"{height}x{width}; unfold the image before the patch embedding"
            )
        frames = pixel_values.size(2)
        if frames < self.temporal_patch_size:
            repeat = self.temporal_patch_size - frames
            pixel_values = torch.cat(
                [pixel_values, pixel_values[:, :, -1:].repeat(1, 1, repeat, 1, 1)],
                dim=2,
            )
        elif frames != self.temporal_patch_size:
            raise ValueError(
                f"each row must carry at most {self.temporal_patch_size} frames "
                f"(one temporal patch), got {frames}"
            )
        return self.proj(pixel_values).flatten(1)


class VisionRotaryEmbedding(nn.Module):
    """Two-axis rotary table for a ViT.

    Half the head dimensions rotate by the column position and half by the row
    position, so a token's key depends on where it sits in the picture. The
    output is already in the ``[tokens, dim/2, 2]`` pair form the shared rotary
    operator consumes, which keeps one rotation implementation in the codebase.
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        if head_dim % 4:
            raise ValueError("vision head_dim must be a multiple of four")
        self.head_dim = head_dim
        self.theta = theta
        axis_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta
            ** (torch.arange(0, axis_dim, 2, dtype=torch.float64) / max(axis_dim, 2))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _axis_table(self, device: torch.device) -> Tensor:
        limit = 4096
        positions = torch.arange(limit, dtype=torch.float64, device=device)
        return torch.outer(positions, self.inv_freq.to(device)).float()

    def forward(
        self, grid_thw: Tensor, device: Optional[torch.device] = None
    ) -> Tensor:
        """Per-token angles: ``[sum(t*h*w), head_dim/2, 2]`` cos/sin pairs."""
        if grid_thw.ndim != 2 or grid_thw.size(-1) != 3:
            raise ValueError("grid_thw must be [images, 3] of (time, height, width)")
        table = self._axis_table(device or grid_thw.device)
        pieces = []
        for time, height, width in grid_thw.tolist():
            if max(int(height), int(width)) > table.size(0):
                raise ValueError(
                    f"grid {height}x{width} exceeds the {table.size(0)}-position "
                    "vision rotary table"
                )
            rows = torch.arange(height, device=table.device).repeat_interleave(width)
            cols = torch.arange(width, device=table.device).repeat(height)
            angles = torch.cat((table[rows], table[cols]), dim=-1)
            angles = angles.repeat(int(time), 1)
            pieces.append(torch.stack((angles.cos(), angles.sin()), dim=-1))
        if not pieces:
            return grid_thw.new_zeros(0, self.head_dim // 2, 2, dtype=torch.float32)
        return torch.cat(pieces, dim=0)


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
            cu_seqlens = None
            if grid_thw is not None:
                bounds = torch.cumsum(grid_thw.prod(dim=-1), dim=0).tolist()
                cu_seqlens = [0, *(int(bound) for bound in bounds)]
            out = mla_attention(
                q[None],
                k[None],
                v[None],
                is_causal=False,
                cu_seqlens=cu_seqlens,
            )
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


class SpatialMerge(nn.Module):
    """Fold ``merge x merge`` neighbouring patches into one language token.

    Pure reshape: neighbouring patch features are concatenated along the channel
    axis, which is what makes the following projector's input width
    ``hidden * merge_size ** 2``. No parameters, so the merge cannot drift from
    the checkpoint's grid arithmetic.
    """

    def __init__(self, merge_size: int):
        super().__init__()
        if merge_size < 1:
            raise ValueError("merge_size must be positive")
        self.merge_size = merge_size

    def forward(self, x: Tensor, grid_thw: Tensor) -> Tensor:
        """``[tokens, hidden]`` grid tokens → ``[tokens / m², hidden * m²]``."""
        channels = x.size(-1)
        merged = []
        cursor = 0
        for time, height, width in grid_thw.tolist():
            if height % self.merge_size or width % self.merge_size:
                raise ValueError(
                    f"grid {height}x{width} is not divisible by the spatial merge "
                    f"size {self.merge_size}"
                )
            block = x[cursor : cursor + time * height * width]
            cursor += time * height * width
            block = block.reshape(
                time,
                height // self.merge_size,
                self.merge_size,
                width // self.merge_size,
                self.merge_size,
                channels,
            )
            # Raster order over merged cells, then the m x m neighbourhood inside
            # each cell: the order the following projector was trained on.
            merged.append(
                block.permute(0, 1, 3, 2, 4, 5).reshape(
                    -1, self.merge_size * self.merge_size * channels
                )
            )
        if cursor != x.size(0):
            raise ValueError(f"grid_thw covers {cursor} tokens but {x.size(0)} arrived")
        if not merged:
            return x.new_zeros(0, self.merge_size * self.merge_size * channels)
        return torch.cat(merged, dim=0)


class Projector(nn.Module):
    """Vision width to decoder width, one hidden layer (Qwen-VL's shape)."""

    def __init__(
        self, vision_dim: int, decoder_dim: int, activation_name: str = "gelu"
    ):
        super().__init__()
        self.fc1 = Linear(vision_dim, vision_dim, bias=True)
        self.fc2 = Linear(vision_dim, decoder_dim, bias=True)
        self.act = activation(activation_name)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class DeepStack(nn.Module):
    """Fuse intermediate vision features into early decoder layers.

    Each level is normalized, projected to the decoder width and stored per
    decoder layer, so a decoder can add level ``i`` at layer ``i``. Summing into
    the hidden state is what makes the fusion a residual contribution rather
    than a replacement.
    """

    def __init__(
        self,
        levels: int,
        vision_dim: int,
        decoder_dim: int,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if levels < 1:
            raise ValueError("deep stack needs at least one level")
        self.levels = levels
        self.norms = nn.ModuleList(RMSNorm(vision_dim, norm_eps) for _ in range(levels))
        self.projections = nn.ModuleList(
            Linear(vision_dim, decoder_dim) for _ in range(levels)
        )

    def forward(self, features: Sequence[Tensor]) -> List[Tensor]:
        if len(features) != self.levels:
            raise ValueError(
                f"deep stack expects {self.levels} feature levels, got {len(features)}"
            )
        return [
            projection(norm(feature))
            for norm, projection, feature in zip(self.norms, self.projections, features)
        ]

    @staticmethod
    def inject(hidden_states: Tensor, features: Optional[Tensor]) -> Tensor:
        """Add one level's visual features where the image tokens sit."""
        if features is None:
            return hidden_states
        if features.shape != hidden_states.shape:
            raise ValueError(
                f"deep stack features {tuple(features.shape)} must match the "
                f"hidden states {tuple(hidden_states.shape)}"
            )
        return hidden_states + features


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


def scatter_visual_embeddings(
    inputs_embeds: Tensor, positions: Tensor, visual: Tensor
) -> Tensor:
    """Write image embeddings into the decoder's token embeddings in place.

    Args:
        inputs_embeds: ``[batch, seq, hidden]`` from the token embedding.
        positions: bool ``[batch, seq]`` marking image placeholder tokens.
        visual: ``[image_tokens, hidden]`` in placeholder order.

    Returns:
        A new tensor; the input is left untouched so autograd graphs that hold it
        stay valid.
    """
    if inputs_embeds.ndim != 3:
        raise ValueError("inputs_embeds must be [batch, seq, hidden]")
    if positions.shape != inputs_embeds.shape[:2]:
        raise ValueError("image placeholder mask must match batch and sequence")
    if positions.dtype != torch.bool:
        raise ValueError("image placeholder mask must be boolean")
    slots = int(positions.sum())
    if slots != visual.size(0):
        raise ValueError(
            f"{slots} placeholder tokens for {visual.size(0)} visual embeddings"
        )
    return inputs_embeds.masked_scatter(
        positions.unsqueeze(-1).expand_as(inputs_embeds), visual.to(inputs_embeds.dtype)
    )


def mrope_positions(
    grid_thw: Tensor,
    merge_size: int,
    image_mask: Tensor,
) -> Tensor:
    """Three-axis M-RoPE positions for a batch carrying image placeholders.

    Text tokens advance one step on all three axes. An image's merged patches
    take their own ``(temporal, height, width)`` index on the three axes, all
    offset by the position the image starts at, and the text stream resumes
    ``max(t, h, w)`` later — the offset a checkpoint trained on M-RoPE expects,
    because it is the span the image occupies on its longest axis.

    Args:
        grid_thw: ``[images, 3]`` patch counts, images in placeholder order.
        merge_size: patches merged into one language token per axis.
        image_mask: bool ``[batch, seq]`` marking the image placeholders.

    Returns:
        ``[3, batch, seq]`` int64 positions.
    """
    if image_mask.dtype != torch.bool:
        raise ValueError("image placeholder mask must be boolean")
    if grid_thw.ndim != 2 or grid_thw.size(-1) != 3:
        raise ValueError("grid_thw must be [images, 3] of (time, height, width)")
    batch, seq = image_mask.shape
    grids = [[int(value) for value in row] for row in grid_thw.tolist()]
    flags = image_mask.tolist()
    positions = torch.zeros(3, batch, seq, dtype=torch.long, device=image_mask.device)
    next_grid = 0
    for row in range(batch):
        index, cursor = 0, 0
        while index < seq:
            if not flags[row][index]:
                positions[:, row, index] = cursor
                index, cursor = index + 1, cursor + 1
                continue
            end = index
            while end < seq and flags[row][end]:
                end += 1
            if next_grid >= len(grids):
                raise ValueError(
                    "more image placeholders than grid_thw rows; one run of "
                    "placeholders per image is required"
                )
            time, height, width = grids[next_grid]
            next_grid += 1
            if height % merge_size or width % merge_size:
                raise ValueError(
                    f"grid {height}x{width} is not divisible by the merge size "
                    f"{merge_size}"
                )
            grid_t, grid_h, grid_w = (
                max(1, time),
                height // merge_size,
                width // merge_size,
            )
            cells = grid_t * grid_h * grid_w
            if end - index != cells:
                raise ValueError(
                    f"image placeholders run {end - index} tokens but the grid "
                    f"merges to {cells}"
                )
            span = torch.arange(cells, device=image_mask.device)
            positions[0, row, index:end] = span // (grid_h * grid_w) + cursor
            positions[1, row, index:end] = ((span // grid_w) % grid_h) + cursor
            positions[2, row, index:end] = span % grid_w + cursor
            index = end
            cursor += max(grid_t, grid_h, grid_w)
    if next_grid != len(grids):
        raise ValueError(
            f"{len(grids) - next_grid} grid_thw row(s) have no placeholders"
        )
    return positions


class VisionFactory(BaseFactory[nn.Module]):
    """Registry for alternate vision towers."""
