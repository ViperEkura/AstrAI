"""Immutable operator selections, nested scopes, registry, and process defaults."""

from __future__ import annotations

import logging
import threading
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Optional, Set, Tuple

from astrai import envs

logger = logging.getLogger(__name__)

_BUILTIN_OPERATIONS = (
    "attention",
    "gdn",
    "gdn_chunk",
    "gdn_step",
    "mla",
    "mla_attention",
    "mla_absorb",
    "rotary",
    "swiglu",
    "syrk",
    "symm",
)
_OPERATIONS: Set[str] = set(_BUILTIN_OPERATIONS)
_FAMILY_BACKENDS: Dict[str, Set[str]] = {}
_registry_lock = threading.Lock()

_process_lock = threading.Lock()
_process_choices: Optional[Dict[str, str]] = None
_process_map: Optional[Mapping[str, str]] = None
_process_tuple: Optional[Tuple[Tuple[str, str], ...]] = None
_default_snapshot: Optional["OpSelection"] = None
_selection_revision = 0


def register_operation(
    operation: str,
    *,
    family: Optional[str] = None,
    backends: Iterable[str] = (),
) -> None:
    """Register an operator name, its optional family, and known backend names."""
    fam = family or operation
    with _registry_lock:
        _OPERATIONS.add(operation)
        _OPERATIONS.add(fam)
        bucket = _FAMILY_BACKENDS.setdefault(fam, set())
        bucket.update(backends)


def is_family_backend(family: str, backend_name: str) -> bool:
    """Return True if any operator registered under ``family`` recognizes ``backend_name``."""
    return backend_name in _FAMILY_BACKENDS.get(family, ())


def _publish_process_locked(choices: Dict[str, str]) -> None:
    global _process_choices, _process_map, _process_tuple, _default_snapshot
    _process_choices = dict(choices)
    _process_map = MappingProxyType(_process_choices)
    _process_tuple = tuple(_process_choices.items())
    _default_snapshot = OpSelection((), _process_tuple)


def _ensure_process() -> None:
    if _process_choices is not None:
        return
    with _process_lock:
        if _process_choices is not None:
            return
        choices: Dict[str, str] = {}
        for item in envs.ASTRAI_OPS.split(","):
            item = item.strip()
            if not item:
                continue
            operation, sep, name = item.partition("=")
            operation = operation.strip()
            if sep and operation in _OPERATIONS and name.strip():
                choices[operation] = name.strip()
            else:
                logger.warning("ASTR_OPS: ignoring invalid entry %r", item)
        if envs.ASTRAI_BATCH_INVARIANT and "attention" not in choices:
            choices["attention"] = "cuda_consistent"
        _publish_process_locked(choices)


def _get_process_map() -> Mapping[str, str]:
    if _process_choices is None:
        _ensure_process()
    assert _process_map is not None
    return _process_map


def _get_process_tuple() -> Tuple[Tuple[str, str], ...]:
    if _process_choices is None:
        _ensure_process()
    assert _process_tuple is not None
    return _process_tuple


def _get_default_snapshot() -> "OpSelection":
    if _process_choices is None:
        _ensure_process()
    assert _default_snapshot is not None
    return _default_snapshot


def _seed_process() -> Dict[str, str]:
    return dict(_get_process_map())


def set_op(operation: str, implementation: Optional[str] = None) -> None:
    """Set a soft, process-wide choice; None clears it."""
    if operation not in _OPERATIONS:
        raise ValueError(f"unknown operator family {operation!r}")
    _ensure_process()
    with _process_lock:
        choices = dict(_process_choices or ())
        if implementation is None:
            choices.pop(operation, None)
        else:
            choices[operation] = implementation
        _publish_process_locked(choices)


def _lookup_choice(
    choices_map: Mapping[str, Any],
    process_map: Mapping[str, str],
    operation: str,
    family: Optional[str] = None,
) -> Tuple[Optional[Any], str]:
    value = choices_map.get(operation)
    if value is not None:
        return value, "context"
    value = process_map.get(operation)
    if value is not None:
        return value, "env"
    if family and family != operation:
        value = choices_map.get(family)
        if value is not None:
            return value, "context_family"
        value = process_map.get(family)
        if value is not None:
            return value, "env"
    return None, "chain"


_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True)
class OpSelection:
    """One in-process snapshot; object choices retain their identity."""

    choices: Tuple[Tuple[str, Any], ...] = ()
    process_choices: Optional[Tuple[Tuple[str, str], ...]] = None
    _choices_map: Mapping[str, Any] = field(
        init=False, repr=False, compare=False, default=_EMPTY_MAP
    )
    _process_map: Optional[Mapping[str, str]] = field(
        init=False, repr=False, compare=False, default=None
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_choices_map",
            MappingProxyType(dict(self.choices)) if self.choices else _EMPTY_MAP,
        )
        object.__setattr__(
            self,
            "_process_map",
            MappingProxyType(dict(self.process_choices))
            if self.process_choices is not None
            else None,
        )

    def get(self, operation: str) -> Optional[Any]:
        return self._choices_map.get(operation)

    def choice(
        self, operation: str, family: Optional[str] = None
    ) -> Tuple[Optional[Any], str]:
        proc = self._process_map if self._process_map is not None else _EMPTY_MAP
        return _lookup_choice(self._choices_map, proc, operation, family)

    def process(self) -> Dict[str, str]:
        return dict(self._process_map) if self._process_map is not None else {}

    def with_choices(self, choices: Mapping[str, Any]) -> "OpSelection":
        merged = dict(self._choices_map)
        merged.update(choices)
        return OpSelection(tuple(merged.items()), self.process_choices)


class OpContext:
    """Own selection scopes; snapshots can be installed in a worker."""

    def __init__(self) -> None:
        self._current: ContextVar[Optional[OpSelection]] = ContextVar(
            "astrai_op_selection", default=None
        )

    def _state(self) -> OpSelection:
        return self._current.get() or OpSelection()

    def resolve(
        self, operation: str, family: Optional[str] = None
    ) -> Tuple[Optional[Any], str]:
        """Zero-allocation hot-path lookup for ``(choice, origin)``."""
        state = self._current.get()
        if state is None:
            return _lookup_choice(_EMPTY_MAP, _get_process_map(), operation, family)
        proc = (
            state._process_map if state._process_map is not None else _get_process_map()
        )
        return _lookup_choice(state._choices_map, proc, operation, family)

    def snapshot(self) -> OpSelection:
        state = self._current.get()
        if state is None:
            return _get_default_snapshot()
        if state.process_choices is None:
            return OpSelection(state.choices, _get_process_tuple())
        return state

    @contextmanager
    def scope(self, **choices: Any) -> Generator:
        unknown = choices.keys() - _OPERATIONS
        if unknown:
            raise ValueError(f"unknown operator family {sorted(unknown)[0]!r}")
        token = self._current.set(self._state().with_choices(choices))
        try:
            yield
        finally:
            self._current.reset(token)

    @contextmanager
    def install(self, snapshot: OpSelection) -> Generator:
        if not isinstance(snapshot, OpSelection):
            raise TypeError("snapshot must be an OpSelection")
        token = self._current.set(snapshot)
        try:
            yield
        finally:
            self._current.reset(token)


op_context = OpContext()
op_backend = op_context.scope
snapshot_op_selection = op_context.snapshot
use_op_selection = op_context.install


def invalidate_selection_cache() -> None:
    """Advance the token after a compiled kernel becomes available."""
    global _selection_revision
    _selection_revision += 1


def selection_cache_token(
    operation: str, family: Optional[str] = None
) -> Optional[int]:
    choice, _ = op_context.resolve(operation, family)
    if choice is not None:
        return None
    return _selection_revision
