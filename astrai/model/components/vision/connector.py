"""Vision-to-language connectors: projector, deep-stack fusion, and M-RoPE positions."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from astrai.model.components.linear import Linear
from astrai.model.components.norm import RMSNorm
from astrai.model.components.vision.patch import SpatialMerge, activation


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


__all__ = [
    "DeepStack",
    "Projector",
    "mrope_positions",
    "scatter_visual_embeddings",
]
