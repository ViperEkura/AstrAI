"""Physical tensor storages for paged KV, MLA latent, and recurrent GDN caches."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

from astrai.inference.cache.specs import LatentSpec, PagedKVSpec, RecurrentSpec
from astrai.inference.cache.view import LatentLayerHandle


class CacheStorage(ABC):
    """Uniform runtime contract for per-family cache storage."""

    layer_ids: Tuple[int, ...]
    is_paged: bool

    def __init__(self, layer_ids: Tuple[int, ...]) -> None:
        self.layer_ids = layer_ids
        self._slot_of: Dict[int, int] = {
            layer_id: idx for idx, layer_id in enumerate(layer_ids)
        }

    def _slot(self, layer_id: int) -> int:
        slot = self._slot_of.get(layer_id)
        if slot is None:
            raise KeyError(f"layer {layer_id} not managed by {type(self).__name__}")
        return slot

    @abstractmethod
    def layer(self, layer_id: int) -> Any:
        """Return the raw tensor or tensor pair for *layer_id*."""

    def handle(self, layer_id: int) -> Any:
        """Return the object placed into :attr:`BaseKVCache.layers`."""
        return self.layer(layer_id)

    def reset_slots(self, slots: Sequence[int]) -> None:
        """Reset per-request state for *slots* (no-op for paged storages)."""


class KVStorage(CacheStorage):
    """Per-layer K/V storage indexed by physical page and in-page position."""

    is_paged = True

    def __init__(
        self,
        size: int,
        spec: PagedKVSpec,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.size = size
        self.spec = spec
        self.page_size = page_size
        n_pages = size // page_size
        with torch.inference_mode(False):
            self.k_buffer = torch.empty(
                (spec.n_layers, n_pages, page_size, spec.n_kv_heads, spec.head_dim),
                device=device,
                dtype=dtype,
            )
            self.v_buffer = torch.empty(
                (spec.n_layers, n_pages, page_size, spec.n_kv_heads, spec.head_dim),
                device=device,
                dtype=dtype,
            )
        self.layer_views = tuple(
            (self.k_buffer[i].detach(), self.v_buffer[i].detach())
            for i in range(spec.n_layers)
        )

    def layer(self, layer_id: int) -> Tuple[Tensor, Tensor]:
        return self.layer_views[self._slot(layer_id)]


class LatentStorage(CacheStorage):
    """Per-layer single-tensor MLA latent storage indexed by physical page."""

    is_paged = True

    def __init__(
        self,
        size: int,
        spec: LatentSpec,
        page_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.size = size
        self.spec = spec
        self.page_size = page_size
        with torch.inference_mode(False):
            self.buffer = torch.empty(
                (spec.n_layers, size // page_size, page_size, 1, spec.latent_dim),
                device=device,
                dtype=dtype,
            )
        self.layer_views = tuple(self.buffer[i].detach() for i in range(spec.n_layers))

    def layer(self, layer_id: int) -> Tensor:
        return self.layer_views[self._slot(layer_id)]

    def handle(self, layer_id: int) -> LatentLayerHandle:
        return LatentLayerHandle(
            storage=self, buffer=self.layer(layer_id), layer_id=layer_id
        )

    def write_prefill(
        self,
        layer_id: int,
        page_table: Tensor,
        past: Tensor,
        latent: Tensor,
        cu_seqlens: Optional[Tensor] = None,
    ) -> None:
        buf = self.layer(layer_id)
        ps = self.page_size
        past_l = past.long()
        if cu_seqlens is None:
            batch, seq_len = latent.shape[0], latent.shape[1]
            b_idx = torch.arange(batch, device=latent.device).unsqueeze(1)
            pos = past_l.unsqueeze(1) + torch.arange(
                seq_len, device=latent.device
            ).unsqueeze(0)
            buf[page_table[b_idx, pos // ps].long(), pos % ps] = latent
        else:
            bounds = cu_seqlens.tolist()
            for b in range(len(bounds) - 1):
                start, end = bounds[b], bounds[b + 1]
                pos = past_l[b] + torch.arange(end - start, device=latent.device)
                buf[page_table[b, pos // ps].long(), pos % ps] = latent[start:end]

    def gather_seq(self, layer_id: int, page_row: Tensor, total_len: int) -> Tensor:
        buf = self.layer(layer_id)
        ps = self.page_size
        t = torch.arange(total_len, device=page_row.device)
        return buf[page_row[t // ps].long(), t % ps].unsqueeze(0)

    def write_decode_and_gather(
        self,
        layer_id: int,
        page_table: Tensor,
        pos: Tensor,
        latent_token: Tensor,
        *,
        capturing: bool = False,
        attn_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        buf = self.layer(layer_id)
        ps = self.page_size
        pos_l = pos.long()
        batch = latent_token.shape[0]
        b_idx = torch.arange(batch, device=latent_token.device)
        buf[page_table[b_idx, pos_l // ps].long(), pos_l % ps] = latent_token

        if capturing:
            max_len = page_table.size(1) * ps
            t = torch.arange(max_len, device=latent_token.device)
            t_clamped = torch.minimum(t.unsqueeze(0), pos_l.unsqueeze(1))
            mask = (t.unsqueeze(0) <= pos_l.unsqueeze(1))[:, None, None, :]
        else:
            max_len = int(pos_l.max().item()) + 1
            t = torch.arange(max_len, device=latent_token.device)
            t_clamped = torch.minimum(t.unsqueeze(0), pos_l.unsqueeze(1))
            mask = (
                attn_mask
                if int(pos_l.min().item()) == int(pos_l.max().item())
                else (t.unsqueeze(0) <= pos_l.unsqueeze(1))[:, None, None, :]
            )
        lat_hist = buf[
            page_table[b_idx.unsqueeze(1), t_clamped // ps].long(),
            t_clamped % ps,
        ]
        return lat_hist, mask


class RecurrentStateStorage(CacheStorage):
    """Per-layer GDN inference state indexed by active request slot."""

    is_paged = False

    def __init__(
        self,
        spec: RecurrentSpec,
        max_batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        super().__init__(spec.layer_ids)
        self.spec = spec
        self.max_batch_size = max_batch_size
        self.device = device
        self.dtype = dtype
        with torch.inference_mode(False):
            self.conv_buffer = torch.zeros(
                (spec.n_layers, max_batch_size, spec.conv_width, spec.conv_channels),
                device=device,
                dtype=dtype,
            )
            self.recurrent_buffer = torch.zeros(
                (
                    spec.n_layers,
                    max_batch_size,
                    spec.n_value_heads,
                    spec.key_dim,
                    spec.value_dim,
                ),
                device=device,
                dtype=torch.float32,
            )
        self.layer_views = tuple(
            (self.conv_buffer[i].detach(), self.recurrent_buffer[i].detach())
            for i in range(spec.n_layers)
        )

    def layer(self, layer_id: int) -> Tuple[Tensor, Tensor]:
        return self.layer_views[self._slot(layer_id)]

    def reset_slots(self, slots: Sequence[int]) -> None:
        if not slots:
            return
        idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
        with torch.inference_mode(False):
            self.conv_buffer.index_fill_(1, idx, 0)
            self.recurrent_buffer.index_fill_(1, idx, 0.0)


__all__ = [
    "CacheStorage",
    "KVStorage",
    "LatentStorage",
    "RecurrentStateStorage",
]
