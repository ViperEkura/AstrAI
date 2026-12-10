"""Decoding-time logit caps for structured block closure and token budgets."""

from dataclasses import dataclass, replace
from typing import Optional, Protocol, Sequence, Tuple, runtime_checkable

from torch import Tensor


@runtime_checkable
class LogitCap(Protocol):
    """Decoding-time logit constraint applied per request before sampling."""

    def with_eos(self, eos_token_ids: Tuple[int, ...]) -> "LogitCap":
        """Return a cap bound to the request's EOS token ids when needed."""
        ...

    def apply(
        self,
        logits_row: Tensor,
        output_ids: Sequence[int],
        filter_value: float = -float("inf"),
    ) -> None:
        """Mutate ``logits_row`` (1D vocab tensor) in place for one decode step."""
        ...


@dataclass(frozen=True)
class BlockCap:
    """Closure, nesting, count, and token-budget cap for an <open>...</close> block.

    State is derived purely from ``output_ids`` so the cap stays immutable across
    the core/worker execution boundary:
    - While open:
      - If ``max_tokens`` is reached, force ``close_id`` by masking all other ids.
      - Otherwise mask ``eos_token_ids`` and ``open_id`` (prevent unclosed EOS and nesting).
    - While closed:
      - Mask ``close_id`` (prevent stray closing tags).
      - If ``max_blocks`` is reached, also mask ``open_id`` (cap total block count).
    """

    close_id: int
    open_id: Optional[int] = None
    starts_open: bool = False
    max_tokens: Optional[int] = None
    max_blocks: Optional[int] = None
    eos_token_ids: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        if self.max_blocks is not None and self.max_blocks < 0:
            raise ValueError("max_blocks must be >= 0")

    def with_eos(self, eos_token_ids: Tuple[int, ...]) -> "BlockCap":
        if self.eos_token_ids or not eos_token_ids:
            return self
        return replace(self, eos_token_ids=eos_token_ids)

    def _state(self, output_ids: Sequence[int]) -> Tuple[bool, int, int]:
        """Return ``(in_block, tokens_in_block, completed_blocks)``."""
        in_block = self.starts_open
        tokens_in_block = 0
        completed_blocks = 0
        for tid in output_ids:
            if in_block:
                if tid == self.close_id:
                    in_block = False
                    tokens_in_block = 0
                    completed_blocks += 1
                else:
                    tokens_in_block += 1
            elif self.open_id is not None and tid == self.open_id:
                in_block = True
                tokens_in_block = 0
        return in_block, tokens_in_block, completed_blocks

    def apply(
        self,
        logits_row: Tensor,
        output_ids: Sequence[int],
        filter_value: float = -float("inf"),
    ) -> None:
        vocab = logits_row.size(-1)
        close_id = self.close_id
        if not (0 <= close_id < vocab):
            return
        in_block, tokens_in_block, completed_blocks = self._state(output_ids)
        if in_block:
            if self.max_tokens is not None and tokens_in_block >= self.max_tokens:
                saved = logits_row[close_id].clone()
                logits_row.fill_(filter_value)
                logits_row[close_id] = saved
                return
            for tid in self.eos_token_ids:
                if 0 <= tid < vocab and tid != close_id:
                    logits_row[tid] = filter_value
            if (
                self.open_id is not None
                and 0 <= self.open_id < vocab
                and self.open_id != close_id
            ):
                logits_row[self.open_id] = filter_value
        else:
            logits_row[close_id] = filter_value
            if (
                self.max_blocks is not None
                and completed_blocks >= self.max_blocks
                and self.open_id is not None
                and 0 <= self.open_id < vocab
            ):
                logits_row[self.open_id] = filter_value
