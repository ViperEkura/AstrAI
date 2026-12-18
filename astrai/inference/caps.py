"""Decoding-time logit caps for structured block closure and token budgets."""

import re
from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from torch import Tensor

_OPEN_TAG_RE = re.compile(r"^<([A-Za-z0-9_]+)>$")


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

    def advance_state(
        self, state: Tuple[bool, int, int], token_ids: Sequence[int]
    ) -> Tuple[bool, int, int]:
        """Advance ``(in_block, tokens_in_block, completed_blocks)`` over new tokens."""
        in_block, tokens_in_block, completed_blocks = state
        close_id = self.close_id
        open_id = self.open_id
        for tid in token_ids:
            if in_block:
                if tid == close_id:
                    in_block = False
                    tokens_in_block = 0
                    completed_blocks += 1
                else:
                    tokens_in_block += 1
            elif open_id is not None and tid == open_id:
                in_block = True
                tokens_in_block = 0
        return in_block, tokens_in_block, completed_blocks

    def _state(self, output_ids: Sequence[int]) -> Tuple[bool, int, int]:
        """Return ``(in_block, tokens_in_block, completed_blocks)``."""
        return self.advance_state((self.starts_open, 0, 0), output_ids)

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


def _added_token_map(tokenizer) -> Dict[str, int]:
    """Extract ``{content: token_id}`` from AstrAI or HuggingFace tokenizers."""
    if hasattr(tokenizer, "get_added_vocab"):
        return {str(k): int(v) for k, v in tokenizer.get_added_vocab().items()}
    inner = getattr(tokenizer, "_tokenizer", None)
    if inner is not None and hasattr(inner, "get_added_tokens_decoder"):
        return {
            str(tok.content): int(tid)
            for tid, tok in inner.get_added_tokens_decoder().items()
        }
    return {}


def lookup_added_token_id(tokenizer, token: str) -> Optional[int]:
    """Return the id of ``token`` from added-token metadata without calling ``encode``."""
    return _added_token_map(tokenizer).get(token)


def discover_tag_pairs(tokenizer) -> Dict[str, Tuple[int, int]]:
    """Discover all single-token ``<name>`` / ``</name>`` pairs in ``tokenizer``."""
    added = _added_token_map(tokenizer)
    pairs: Dict[str, Tuple[int, int]] = {}
    for content, open_id in sorted(added.items(), key=lambda kv: kv[1]):
        match = _OPEN_TAG_RE.match(content)
        if match is None:
            continue
        name = match.group(1)
        close_id = added.get(f"</{name}>")
        if close_id is not None and close_id != open_id:
            pairs[name] = (open_id, close_id)
    return pairs


def _is_unclosed_in_tail(tail_ids: Sequence[int], open_id: int, close_id: int) -> bool:
    in_block = False
    for tid in tail_ids:
        if in_block:
            if tid == close_id:
                in_block = False
        elif tid == open_id:
            in_block = True
    return in_block


def build_closure_caps(
    tag_pairs: Mapping[str, Tuple[int, int]],
    prompt_ids: Sequence[int],
    *,
    im_start_id: Optional[int] = None,
    budgets: Optional[Mapping[str, int]] = None,
    max_blocks: Optional[Mapping[str, Optional[int]]] = None,
) -> Tuple[BlockCap, ...]:
    """Build :class:`BlockCap` instances for all discovered paired tags.

    Only the tail after the last ``im_start_id`` (when present) is inspected to
    determine ``starts_open``, preventing user-supplied text in earlier turns
    from falsely marking a block as pre-opened.
    """
    if not tag_pairs:
        return ()
    tail: Sequence[int] = prompt_ids
    if im_start_id is not None:
        for idx in range(len(prompt_ids) - 1, -1, -1):
            if prompt_ids[idx] == im_start_id:
                tail = prompt_ids[idx + 1 :]
                break
    caps = []
    for name, (open_id, close_id) in tag_pairs.items():
        starts_open = _is_unclosed_in_tail(tail, open_id, close_id)
        budget = budgets.get(name) if budgets else None
        if max_blocks is not None and name in max_blocks:
            blocks = max_blocks[name]
        else:
            blocks = 1 if starts_open else None
        caps.append(
            BlockCap(
                open_id=open_id,
                close_id=close_id,
                starts_open=starts_open,
                max_tokens=budget,
                max_blocks=blocks,
            )
        )
    return tuple(caps)


def resolve_closure_caps(
    tag_pairs: Mapping[str, Tuple[int, int]],
    prompt_ids: Sequence[int],
    *,
    im_start_id: Optional[int] = None,
    ensure_token_closure: bool = False,
    thinking_budget: Optional[int] = None,
    cap_budgets: Optional[Mapping[str, int]] = None,
) -> Tuple[BlockCap, ...]:
    """Resolve closure and/or ``<think>`` budget caps for a single prompt."""
    budgets: Dict[str, int] = dict(cap_budgets or {})
    if thinking_budget is not None:
        budgets.setdefault("think", thinking_budget)
    if ensure_token_closure:
        return build_closure_caps(
            tag_pairs,
            prompt_ids,
            im_start_id=im_start_id,
            budgets=budgets or None,
        )
    if thinking_budget is not None:
        think_pair = tag_pairs.get("think")
        if think_pair is None:
            raise ValueError("tokenizer does not define <think>/</think> tag pair")
        return (
            BlockCap(
                open_id=think_pair[0],
                close_id=think_pair[1],
                starts_open=True,
                max_tokens=thinking_budget,
                max_blocks=1,
            ),
        )
    return ()
