"""Implicit per-step execution context for cached inference forward passes."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional, Protocol, runtime_checkable

from torch import Tensor


@runtime_checkable
class LatentHandle(Protocol):
    """Minimal per-layer handle contract consumed by MLA during cached forward."""

    storage: Any
    buffer: Tensor
    layer_id: int


@runtime_checkable
class ForwardCacheView(Protocol):
    """Minimal step-level cache view contract read by attention layers."""

    is_decode: bool
    page_table: Tensor
    cache_seqlens: Tensor
    req_indices: Optional[Tensor]

    def layer(self, index: int) -> Any: ...


_CURRENT_CACHE: ContextVar[Optional[Any]] = ContextVar(
    "astrai_current_cache", default=None
)


def get_forward_cache() -> Optional[Any]:
    """Return the cache view bound to the current forward step, or None."""
    return _CURRENT_CACHE.get()


@contextmanager
def use_forward_cache(cache: Optional[Any]) -> Iterator[None]:
    """Bind *cache* for the duration of one forward (or CUDA graph capture)."""
    token = _CURRENT_CACHE.set(cache)
    try:
        yield
    finally:
        _CURRENT_CACHE.reset(token)


__all__ = [
    "ForwardCacheView",
    "LatentHandle",
    "get_forward_cache",
    "use_forward_cache",
]
