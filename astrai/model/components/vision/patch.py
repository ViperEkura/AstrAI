"""Vision patch embedding, 2D rotary embeddings, and spatial patch merging."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from astrai.model.components.initialization import should_initialize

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
        self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)

    def _compute_inv_freq(self, device: Optional[torch.device] = None) -> Tensor:
        axis_dim = self.head_dim // 2
        return 1.0 / (
            self.theta
            ** (
                torch.arange(0, axis_dim, 2, dtype=torch.float64, device=device)
                / max(axis_dim, 2)
            )
        )

    def _apply(self, fn, recurse: bool = True):
        buf = self.inv_freq
        probe = fn(torch.empty(0, device=buf.device, dtype=buf.dtype))
        if buf.is_meta and probe.device.type != "meta":
            self.inv_freq = self._compute_inv_freq(device=probe.device)
            return self
        if probe.dtype != torch.float64:
            self.inv_freq = buf.to(device=probe.device)
            return self
        return super()._apply(fn, recurse=recurse)

    def _axis_table(self, device: torch.device) -> Tensor:
        limit = 4096
        positions = torch.arange(limit, dtype=torch.float64, device=device)
        return torch.outer(
            positions, self.inv_freq.to(device=device, dtype=torch.float64)
        ).float()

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


__all__ = [
    "VISION_ACTIVATIONS",
    "PatchEmbed",
    "SpatialMerge",
    "VisionRotaryEmbedding",
    "activation",
]
