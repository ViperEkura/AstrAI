"""Pre-allocated buffers for the inference decode hot path.

Mirrors FlashInfer / SGLang's global workspace pattern: all decode buffers have stable addresses after the first bind. Each step
reads/writes fixed-address tensors with zero ``torch.empty`` calls during
the hot loop — a prerequisite for CUDA-graph capture.
"""

from itertools import accumulate
from typing import TYPE_CHECKING, List, Sequence

import torch
from torch import Tensor

from astrai.config.inference_config import DEFAULT_INFERENCE_CONFIG
from astrai.inference.interface import ExecutionRequest
from astrai.model.kv_cache import DecodeKVCache, KVCache, PrefillKVCache

if TYPE_CHECKING:
    from astrai.inference.cache import BlockPool

_CONFIG = DEFAULT_INFERENCE_CONFIG
MAX_SPLITS = _CONFIG.max_splits


def _direct_prefill_slots(
    pages: Tensor,
    lengths: Sequence[int],
    page_size: int,
    device: torch.device,
) -> Tensor:
    """Physical cache slots for a THD batch whose requests all start at zero."""
    lengths_t = torch.as_tensor(lengths, dtype=torch.long, device=device)
    offsets = torch.cat((lengths_t.new_zeros(1), lengths_t.cumsum(0)))
    tokens = torch.arange(int(offsets[-1]), dtype=torch.long, device=device)
    rows = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.long, device=device), lengths_t
    )
    pos = tokens - offsets[rows]
    page_ids = pages[rows, pos // page_size].long()
    return page_ids * page_size + pos % page_size


class InferenceWorkspace:
    """Reusable fixed-shape per-step buffers for decode.

    Buffers are sized for the maximum batch and sliced for each step:

    - ``input_ids``: per-step token IDs filled from host — values are
      staged through a pinned buffer and bulk-copied into the stable
      device buffer (fixed address for CUDA-graph capture).
    - KV-cache bind metadata (request rows, page table, past lengths, query offsets), written by
      ``InferenceWorkspace.bind`` when the model runner passes this workspace.
    - ``o_part`` / ``ml_part``: split-KV partial result buffers
      (mirrors FlashInfer's workspace).  One global alloc, reused by every
      decode step across all layers.  Sliced views are passed to the CUDA
      attention kernel so its internal ``torch.empty`` hot-path alloc goes
      through a stable address (CUDA-graph capturable).

    No re-allocation while the server's bounds are respected.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_q_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.max_batch_size = max_batch_size
        self.head_dim = head_dim
        self.device = device
        o_part_dim = head_dim

        # Invariant: all workspace buffers are plain (non-inference)
        # tensors.  The scheduler's loop thread mutates them in-place every
        # step without any ambient inference-mode context — the mode is
        # thread-local and the loop runs on its own thread.  Inference
        # identity is fixed at construction and cannot be revoked later,
        # so allocation must force the mode off: callers that build the
        # engine inside ``torch.inference_mode()`` (e.g.
        # ``scripts/tools/generate.py``) would otherwise create inference
        # tensors that reject off-thread in-place updates.
        with torch.inference_mode(False):
            # Per-step token IDs.  Values come from host Python lists every
            # step, so the device buffer is pre-allocated (stable address for
            # CUDA-graph capture) and filled via a host staging buffer.
            self.input_ids = torch.empty(
                (max_batch_size,), dtype=torch.long, device=device
            )
            self._pin = torch.empty(
                (max_batch_size,),
                dtype=torch.long,
                pin_memory=torch.cuda.is_available()
                and torch.device(device).type == "cuda",
            )

            # KV-cache bind metadata (fixed shape, written by
            # ``InferenceWorkspace.bind`` when the model runner passes this
            # workspace).  Stable addresses make the decode forward
            # CUDA-graph capturable.
            self.req_pool_indices = torch.empty(
                (max_batch_size,), dtype=torch.int32, device=device
            )
            self.req_slots = torch.empty(
                (max_batch_size,), dtype=torch.long, device=device
            )
            self.cache_seqlens = torch.empty(
                max_batch_size, dtype=torch.int32, device=device
            )
            self.cu_seqlens_q = torch.empty(
                max_batch_size + 1, dtype=torch.int32, device=device
            )
            # The pool knows page size. Allocate this graph-stable table at first bind.
            self.page_table = None
            self._empty_page_table = torch.empty(
                (max_batch_size, 0), dtype=torch.int32, device=device
            )
            self._source_table = None
            self._page_version = -1
            self._rows = ()
            self._positions = ()
            self._decode = None

            # Split-KV partial-result buffers for decode (persistent, one
            # global alloc per process — mirrors FlashInfer's workspace
            # pattern).  Shape:
            # [max_batch_size, max_q_heads, MAX_SPLITS, o_part_dim] (o_part)
            # [max_batch_size, max_q_heads, MAX_SPLITS, 2]          (ml_part)
            self.o_part = torch.empty(
                (max_batch_size, max_q_heads, MAX_SPLITS, o_part_dim),
                dtype=torch.float32,
                device=device,
            )
            self.ml_part = torch.empty(
                (max_batch_size, max_q_heads, MAX_SPLITS, 2),
                dtype=torch.float32,
                device=device,
            )

            # Decode output buffer (graph-safe pre-alloc).  Shape matches the
            # decode kernel's output: [batch, q_head, head_dim].
            self.output = torch.empty(
                (max_batch_size, max_q_heads, head_dim),
                dtype=dtype,
                device=device,
            )

    def bind(
        self,
        pool: "BlockPool",
        entries: Sequence[ExecutionRequest],
        *,
        direct_prefill: bool = False,
    ) -> KVCache:
        """Bind a homogeneous execution batch to graph-stable tensor views."""
        b = len(entries)
        rows = tuple(entry.cache_slot for entry in entries)
        if not rows or min(rows) < 0:
            raise ValueError("batch contains an unallocated cache slot")
        table, version = pool.page_table, pool.page_table_version
        changed = self._source_table is not table or self._rows != rows
        if changed:
            row_tensor = torch.as_tensor(rows, dtype=torch.int32, device=self.device)
            self.req_pool_indices[:b].copy_(row_tensor)
            self.req_slots[:b].copy_(row_tensor)
        if pool.has_paged:
            if self.page_table is None or self.page_table.size(1) != table.size(1):
                with torch.inference_mode(False):
                    self.page_table = table.new_empty(
                        (self.max_batch_size, table.size(1))
                    )
            if changed or version != self._page_version:
                torch.index_select(
                    table, 0, self.req_pool_indices[:b], out=self.page_table[:b]
                )
            bound_pages = self.page_table[:b]
        else:
            bound_pages = self._empty_page_table[:b]
        self._source_table, self._rows, self._page_version = table, rows, version
        if entries[0].phase == "decode":
            positions = tuple(entry.position for entry in entries)
            reuse = not changed and self._decode is not None
            if not reuse:
                self._decode = DecodeKVCache(
                    pool.layer_handles,
                    bound_pages,
                    self.cache_seqlens[:b],
                    self.o_part,
                    self.ml_part,
                    self.output,
                    req_indices=self.req_slots[:b],
                )
            past = self._decode.cache_seqlens
            if reuse and all(
                pos == prev + 1 for pos, prev in zip(positions, self._positions)
            ):
                past.add_(1)
            else:
                past.copy_(
                    torch.as_tensor(positions, dtype=torch.int32, device=self.device)
                )
            self._positions = positions
            return self._decode
        pages, past = bound_pages, self.cache_seqlens[:b]
        self._decode = None
        positions = [entry.position for entry in entries]
        if positions.count(positions[0]) == b:
            past.fill_(positions[0])
        else:
            past.copy_(
                torch.as_tensor(positions, dtype=torch.int32, device=self.device)
            )
        lengths = [entry.num_tokens for entry in entries]
        q_len = lengths[0]
        cu_seqlens_q = None
        # A single-token prefill keeps its prefill schedule even in a uniform batch.
        if q_len == 1 or lengths.count(q_len) != b:
            bounds = [0, *accumulate(lengths)]
            q_len = bounds[-1]
            cu_seqlens_q = self.cu_seqlens_q[: b + 1]
            cu_seqlens_q.copy_(
                torch.tensor(bounds, device=self.device, dtype=torch.int32)
            )
        direct_cu_seqlens = None
        direct_slots = None
        if (
            direct_prefill
            and pool.has_paged
            and pool.page_size > 0
            and all(position == 0 for position in positions)
        ):
            if cu_seqlens_q is None:
                bounds = [0, *accumulate(lengths)]
                direct_cu_seqlens = self.cu_seqlens_q[: b + 1]
                direct_cu_seqlens.copy_(
                    torch.tensor(bounds, device=self.device, dtype=torch.int32)
                )
            else:
                direct_cu_seqlens = cu_seqlens_q
            direct_slots = _direct_prefill_slots(
                pages, lengths, pool.page_size, self.device
            )
        return PrefillKVCache(
            pool.layer_handles,
            pages,
            past,
            cu_seqlens_q,
            q_len=q_len,
            req_indices=self.req_slots[:b],
            direct_prefill=direct_cu_seqlens is not None,
            direct_cu_seqlens=direct_cu_seqlens,
            direct_slots=direct_slots,
        )

    def fill_input_ids(self, ids: List[int]) -> Tensor:
        """Write ``ids`` into the device buffer and return ``[B]``.

        Host values are staged through a pinned buffer and copied synchronously
        into the stable device buffer.
        """
        b = len(ids)
        for i, v in enumerate(ids):
            self._pin[i] = v
        self.input_ids[:b].copy_(self._pin[:b])
        return self.input_ids[:b]

    def fill_input_ids_from_device(self, tokens: Tensor) -> Tensor:
        """Copy device-resident ``[B]`` token ids into the device buffer.

        Steady-state decode fast path: when the executor's cached task
        signature still matches, the previous step's sampled tokens map
        1:1 onto the current slots, so the ids transfer device-to-device
        instead of round-tripping through the host staging buffers.
        """
        b = tokens.size(0)
        self.input_ids[:b].copy_(tokens)
        return self.input_ids[:b]
