"""Rotary position embeddings: one-dimensional text RoPE and multimodal M-RoPE.

Scaling follows the dense HuggingFace implementations (``ntk``, ``linear``,
``dynamic`` and ``yarn``). An unknown scaling type raises instead of silently
rotating with an unscaled table: a wrong frequency table yields fluent-looking
text at long context, which neither a shape nor a dtype check catches.

Three call shapes are accepted for ``position_ids``:

* ``[seq]`` or ``[batch, seq]`` — one position per token, the text case.
* ``[3, batch, seq]`` — temporal/height/width positions for M-RoPE. A text token
  repeats its position on all three axes, so a text-only batch pushed through
  the M-RoPE path returns exactly the one-dimensional table.

The table covers ``max_len`` positions and grows on demand; ``dynamic`` scaling
rebuilds it whenever a longer sequence arrives, which is what makes that variant
different from the static ``ntk`` one.
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

#: Scaling types this module implements. Anything else is a configuration error.
ROPE_SCALING_TYPES = frozenset({"ntk", "linear", "dynamic", "yarn"})

#: Keys a multimodal checkpoint keeps inside ``rope_scaling`` next to the scaling
#: type. They configure M-RoPE rather than the frequency table, so they are read
#: here and are never validated as a scaling block.
_MROPE_KEYS = ("mrope_section", "mrope_interleaved")

#: YaRN's default correction range (HuggingFace's ``beta_fast`` / ``beta_slow``).
_YARN_BETA_FAST = 32.0
_YARN_BETA_SLOW = 1.0


def _table(
    inv_freq: Tensor, length: int, device: Optional[torch.device] = None
) -> Tensor:
    """``[length, dim/2, 2]`` float32 cos/sin pairs for one frequency vector."""
    angles = torch.outer(
        torch.arange(0, length, dtype=torch.float64, device=device), inv_freq
    ).float()
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def get_rotary_emb(
    dim: int,
    max_len: int,
    base: float = 10000,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Precompute cos/sin tables for rotary embedding.

    Returns:
        [max_len, dim/2, 2] (f32) — [cos, sin] pairs.
    """
    return _table(_inv_freq(dim, base, device), max_len, device)


def ntk_base(base: float, dim: int, factor: float) -> float:
    return base * (factor ** (dim / (dim - 2)))


def _inv_freq(dim: int, base: float, device: Optional[torch.device]) -> Tensor:
    """``1 / base**(2i/dim)`` for every frequency pair, in float64."""
    return 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim)
    )


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    """YaRN magnitude scale; 1.0 leaves logits untouched."""
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_attention_scaling(
    factor: float,
    attention_factor: Optional[float],
    mscale: Optional[float],
    mscale_all_dim: Optional[float],
) -> float:
    """Resolve YaRN's cos/sin attention factor, matching HuggingFace's rules."""
    if attention_factor is not None:
        return float(attention_factor)
    if mscale is not None and mscale_all_dim is not None:
        return _yarn_mscale(factor, float(mscale)) / _yarn_mscale(
            factor, float(mscale_all_dim)
        )
    if mscale is not None:
        return _yarn_mscale(factor, float(mscale))
    if mscale_all_dim is not None:
        return _yarn_mscale(factor, float(mscale_all_dim))
    return _yarn_mscale(factor)


def _yarn_correction_dim(
    rotations: float, dim: int, base: float, max_position: int
) -> float:
    return (dim * math.log(max_position / (rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_correction_range(
    dim: int, base: float, max_position: int, beta_fast: float, beta_slow: float
) -> Tuple[float, float]:
    low = math.floor(_yarn_correction_dim(beta_fast, dim, base, max_position))
    high = math.ceil(_yarn_correction_dim(beta_slow, dim, base, max_position))
    return max(0, low), min(dim // 2 - 1, high)


def _yarn_inv_freq(
    dim: int,
    base: float,
    factor: float,
    max_position: int,
    beta_fast: float,
    beta_slow: float,
    device: Optional[torch.device],
) -> Tensor:
    """Interpolate high frequencies to the original span, extrapolate low ones.

    Dimensions whose wavelength is far shorter than the training window keep the
    unscaled frequency (they never wrapped); the rest are stretched by ``factor``.
    The ramp in between is a linear blend over the ``dim / 2`` frequency pairs.
    """
    low, high = _yarn_correction_range(dim, base, max_position, beta_fast, beta_slow)
    if low == high:
        high = low + 0.001
    ramp = torch.clamp(
        (torch.arange(0, dim // 2, dtype=torch.float64, device=device) - low)
        / (high - low),
        0.0,
        1.0,
    )
    keep = 1.0 - ramp
    base_inv = _inv_freq(dim, base, device)
    return (base_inv * keep) + (base_inv / factor * (1.0 - keep))


class RotaryEmbedding(nn.Module):
    """Cos/sin table for text RoPE, plus the M-RoPE merge for multimodal tokens.

    Args:
        dim: rotated width in elements. Must be even.
        max_len: positions to precompute. The table grows on demand.
        base: RoPE theta before scaling.
        rope_scaling: ``{"type": ..., "factor": ..., ...}``. See
            :data:`ROPE_SCALING_TYPES`; ``yarn`` additionally reads ``beta_fast``,
            ``beta_slow``, ``mscale`` and ``mscale_all_dim``.
        mrope_section: three split widths over ``dim / 2`` for M-RoPE. ``None``
            keeps the module purely one-dimensional. A checkpoint that keeps the
            section inside ``rope_scaling`` does not need to repeat it here.
        mrope_interleaved: how the three axis sections are packed. ``False``
            (Qwen2-VL) writes each axis as one contiguous block of its own
            width; ``True`` (Qwen2.5-VL) writes every third slot from each axis
            over ``3 * width`` slots. The two are not interchangeable, and a
            checkpoint only matches the convention it was trained with.
    """

    def __init__(
        self,
        dim: int,
        max_len: int,
        base: float = 10000,
        rope_scaling: Optional[Dict] = None,
        mrope_section: Optional[Sequence[int]] = None,
        mrope_interleaved: Optional[bool] = None,
    ):
        super().__init__()
        if dim < 2 or dim % 2:
            raise ValueError(f"rotary dim must be even and at least 2, got {dim}")
        self.dim = dim
        self.max_len = int(max_len)
        self.base = float(base)
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        scaling = self.rope_scaling or {}
        if mrope_section is None:
            mrope_section = scaling.get("mrope_section")
        if mrope_interleaved is None:
            mrope_interleaved = bool(scaling.get("mrope_interleaved", False))
        self.mrope_interleaved = bool(mrope_interleaved)
        self.mrope_section = (
            tuple(int(width) for width in mrope_section)
            if mrope_section is not None
            else None
        )
        if self.mrope_section is not None:
            if len(self.mrope_section) != 3:
                raise ValueError("mrope_section must carry three axis widths")
            if min(self.mrope_section) < 0 or sum(self.mrope_section) > dim // 2:
                raise ValueError(
                    "mrope_section widths must be non-negative and sum to at most "
                    f"{dim // 2}, got {self.mrope_section}"
                )

        self._scaling_type, self._scaling = self._resolve_scaling(self.rope_scaling)
        self._attention_scaling = self._scaling.get("attention_scaling", 1.0)
        self._set_rotary_buffer(self.max_len)

    @staticmethod
    def _resolve_scaling(scaling: Optional[Dict]) -> Tuple[Optional[str], Dict]:
        """Validate the scaling block once, so forward never re-checks it."""
        if not scaling:
            return None, {}
        # M-RoPE keys ride along in the same block on multimodal checkpoints; a
        # block that holds nothing else describes no scaling at all.
        scaling = {
            key: value for key, value in scaling.items() if key not in _MROPE_KEYS
        }
        if not scaling:
            return None, {}
        scaling_type = scaling.get("type")
        if not scaling_type:
            # ``rope_type`` is the spelling transformers writes today, and
            # ``default`` means the block carries no scaling at all.
            scaling_type = scaling.get("rope_type")
            if scaling_type == "default":
                return None, {}
        if not scaling_type:
            raise ValueError("rope_scaling requires an explicit 'type'")
        if scaling_type not in ROPE_SCALING_TYPES:
            raise ValueError(
                f"unsupported rope_scaling type {scaling_type!r}; supported: "
                f"{sorted(ROPE_SCALING_TYPES)}"
            )
        factor = scaling.get("factor", 1.0)
        if not isinstance(factor, (int, float)) or factor <= 0:
            raise ValueError(f"rope_scaling factor must be positive, got {factor!r}")
        resolved = {"factor": float(factor)}
        if scaling_type == "yarn":
            resolved["beta_fast"] = float(scaling.get("beta_fast", _YARN_BETA_FAST))
            resolved["beta_slow"] = float(scaling.get("beta_slow", _YARN_BETA_SLOW))
            original = scaling.get("original_max_position_embeddings")
            resolved["original_max_position"] = (
                int(original) if original is not None else None
            )
            resolved["attention_scaling"] = _yarn_attention_scaling(
                float(factor),
                scaling.get("attention_factor"),
                scaling.get("mscale"),
                scaling.get("mscale_all_dim"),
            )
        return scaling_type, resolved

    def _inv_freq_for(self, seq_len: int, device: Optional[torch.device]) -> Tensor:
        """Frequency vector for a table covering ``seq_len`` positions."""
        kind, scaling = self._scaling_type, self._scaling
        if kind is None:
            return _inv_freq(self.dim, self.base, device)
        factor = scaling["factor"]
        if kind == "ntk":
            return _inv_freq(self.dim, ntk_base(self.base, self.dim, factor), device)
        if kind == "linear":
            return _inv_freq(self.dim, self.base, device) / factor
        if kind == "yarn":
            window = scaling["original_max_position"] or self.max_len
            return _yarn_inv_freq(
                self.dim,
                self.base,
                factor,
                window,
                scaling["beta_fast"],
                scaling["beta_slow"],
                device,
            )
        # dynamic NTK: the base only grows once the sequence outgrows the window,
        # so the short-context table stays identical to the unscaled one.
        base = self.base
        if seq_len > self.max_len:
            ratio = (factor * seq_len / self.max_len) - (factor - 1.0)
            if ratio > 0:
                base = self.base * ratio ** (self.dim / (self.dim - 2))
        return _inv_freq(self.dim, base, device)

    def _set_rotary_buffer(self, length: int, device: Optional[torch.device] = None):
        table = _table(self._inv_freq_for(length, device), length, device)
        if self._attention_scaling != 1.0:
            table = table * self._attention_scaling
        self.register_buffer("freqs_cis", table, persistent=False)

    def _apply(self, fn, recurse: bool = True):
        buf = self.freqs_cis
        probe = fn(torch.empty(0, device=buf.device, dtype=buf.dtype))
        if buf.is_meta and probe.device.type != "meta":
            self._set_rotary_buffer(buf.shape[0], device=probe.device)
            return self
        if probe.dtype != torch.float32:
            self.freqs_cis = buf.to(device=probe.device)
            return self
        return super()._apply(fn, recurse=recurse)

    def _ensure(self, needed: int) -> None:
        """Grow (or, for ``dynamic``, rebuild) the table to cover ``needed``."""
        current = self.freqs_cis.shape[0]
        if self._scaling_type == "dynamic":
            # Dynamic NTK scales with active length, so rebuild whenever the
            # effective table length grows past max_len or reverts back down.
            target = max(needed, self.max_len)
            if target != current:
                self._set_rotary_buffer(target, self.freqs_cis.device)
            return
        if needed > current:
            grown = max(needed, 2 * current, self.max_len)
            self._set_rotary_buffer(grown, self.freqs_cis.device)

    def _grow_if_needed(self, positions: Tensor) -> None:
        """Size the table for ``positions`` when that can be decided right now.

        Asking for the largest position reads it back to the host, which a CUDA
        graph forbids mid-capture; a capture has to run on a table that already
        covers its positions, so the check is skipped there rather than made
        into a hard failure at a later, unrelated lookup.
        """
        if positions.numel() == 0:
            return
        device = self.freqs_cis.device
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        self._ensure(int(positions.max()) + 1)

    def _positions(self, x: Tensor, position_ids: Optional[Tensor]) -> Tensor:
        if position_ids is None:
            if x.ndim == 2:
                return torch.arange(x.size(0), device=x.device)
            return (
                torch.arange(x.size(1), device=x.device)
                .unsqueeze(0)
                .expand(x.size(0), -1)
            )
        if position_ids.ndim not in (1, 2, 3):
            raise ValueError(
                "position_ids must be [seq], [batch, seq] or [3, batch, seq]"
            )
        if position_ids.ndim == 3 and position_ids.size(0) != 3:
            raise ValueError(
                f"M-RoPE position_ids must carry three axes, got {position_ids.size(0)}"
            )
        return position_ids.to(torch.long)

    def _mrope(self, positions: Tensor) -> Tensor:
        """Merge the three axis tables into one.

        Two packings exist in the wild and a checkpoint only matches its own:
        the block form writes each axis as one contiguous run of its declared
        width, and the interleaved form writes every third slot of the first
        ``3 * width`` slots from that axis. Interleaving is what Qwen2.5-VL
        trains with; Qwen2-VL and its descendants use blocks.
        """
        axes = positions.to(self.freqs_cis.device)
        self._grow_if_needed(axes)
        # [3, B, S] -> [3, B, S, dim/2, 2]
        tables = self.freqs_cis[axes].float()
        half = self.dim // 2
        if self.mrope_interleaved:
            merged = tables[0].clone()
            for axis, offset in ((1, 1), (2, 2)):
                stride = slice(offset, min(self.mrope_section[axis] * 3, half), 3)
                merged[..., stride, :] = tables[axis, ..., stride, :]
            return merged
        out = tables.new_empty(tables.shape[1:])
        cursor = 0
        for index, width in enumerate(self.mrope_section):
            if width == 0:
                continue
            axis = index % 3
            out[..., cursor : cursor + width, :] = tables[
                axis, ..., cursor : cursor + width, :
            ]
            cursor += width
        if cursor < half:
            # Slots past the declared sections keep the first axis, which is the
            # one a text token repeats on all three anyway.
            out[..., cursor:, :] = tables[0, ..., cursor:, :]
        return out

    def forward(self, x: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        """Lookup cos/sin for the given positions.

        Args:
            x: [batch, seq_len, ...] — only batch and seq_len are used.
            position_ids: [seq], [batch, seq_len], or [3, batch, seq_len] for
                M-RoPE.

        Returns:
            [..., dim/2, 2] (f32) — [cos, sin] pairs, batch/seq shaped.
        """
        positions = self._positions(x, position_ids)
        if positions.ndim == 3:
            if self.mrope_section is None:
                raise ValueError(
                    "three-axis position_ids require mrope_section on the embedding"
                )
            return self._mrope(positions)
        self._grow_if_needed(positions)
        return self.freqs_cis[positions.to(self.freqs_cis.device)].float()
