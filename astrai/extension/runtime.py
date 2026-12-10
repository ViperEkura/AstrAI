"""Extension kernel loader, scoped backend selection, and concrete Dispatcher."""

from __future__ import annotations

import glob
import logging
import os
import threading
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor

from astrai import envs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compiled TORCH_LIBRARY discovery & loading
# ---------------------------------------------------------------------------

_LIB_DIR = os.path.dirname(__file__)

_REQUIRED_OPS: Dict[str, Tuple[str, ...]] = {
    "attention": ("attention", "attention_varlen", "attention_with_kvcache"),
    "rotary_emb": ("rotary_emb", "rotary_emb_backward"),
    "swiglu": ("swiglu", "swiglu_backward"),
    "cross_entropy": ("linear_ce_forward", "linear_ce_backward"),
    "gated_deltanet": (
        "gated_deltanet_fwd",
        "gated_deltanet_step",
        "gated_deltanet_bwd",
    ),
    "mla": ("mla_absorb_step",),
    "quantize": ("quantize", "quantize_scaled", "quantize_mxfp8"),
    "newton_schulz": (
        "ns_iterate",
        "ns_syrk_out",
        "ns_symm_out",
        "ns_plan",
        "ns_tiles",
    ),
    "gemm": ("gemm", "gemm_config", "gemm_info", "gemm_probe"),
}


def _discover_kernel_names() -> List[str]:
    names: List[str] = []
    for suffix in (".so", ".pyd"):
        for path in glob.glob(os.path.join(_LIB_DIR, f"_C_*{suffix}")):
            names.append(os.path.basename(path).split(".", 1)[0].removeprefix("_C_"))
    return sorted(set(names))


def _find_library_path(name: str) -> Optional[str]:
    for suffix in (".so", ".pyd"):
        matches = sorted(glob.glob(os.path.join(_LIB_DIR, f"_C_{name}.*{suffix}")))
        if matches:
            return matches[0]
        direct = os.path.join(_LIB_DIR, f"_C_{name}{suffix}")
        if os.path.isfile(direct):
            return direct
    return None


KERNEL_NAMES: List[str] = _discover_kernel_names()
_available: Dict[str, bool] = {}


def _try_load(name: str) -> bool:
    if name not in _available:
        lib_path = _find_library_path(name)
        if lib_path is None:
            logger.warning("kernel '%s' library not found; marking unavailable", name)
            _available[name] = False
            return False
        try:
            torch.ops.load_library(lib_path)
            ops = torch.ops.astrai
            missing = [
                sym for sym in _REQUIRED_OPS.get(name, ()) if not hasattr(ops, sym)
            ]
            if missing:
                logger.warning(
                    "kernel '%s' has no torch.ops.astrai.%s op; marking unavailable",
                    name,
                    missing[0],
                )
                _available[name] = False
            else:
                _available[name] = True
                invalidate_selection_cache()
        except OSError as exc:
            logger.warning(
                "kernel '%s' failed to load (%s); marking unavailable", name, exc
            )
            _available[name] = False
    return _available[name]


def is_available(name: str) -> bool:
    """Return True if the compiled TORCH_LIBRARY ``name`` is loaded."""
    if name not in _available:
        _try_load(name)
    return _available.get(name, False)


def require_op(name: str, op_name: str):
    """Return ``torch.ops.astrai.<op_name>`` if built, else a raising stub."""
    if is_available(name):
        return getattr(torch.ops.astrai, op_name)

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            f"CUDA kernel '{name}' is not available. "
            "Build with CSRC_KERNELS=true (or use the torch-native fallback)."
        )

    return _unavailable


# ---------------------------------------------------------------------------
# Scoped operator backend selection (ContextVar + soft process defaults)
# ---------------------------------------------------------------------------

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
_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})
_STRICT_ORIGINS = frozenset(("explicit", "context", "context_family"))


class _RegistryState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.operations: Set[str] = set(_BUILTIN_OPERATIONS)
        self.family_backends: Dict[str, Set[str]] = {}
        self.process_choices: Optional[Dict[str, str]] = None
        self.process_map: Mapping[str, str] = _EMPTY_MAP
        self.process_tuple: Tuple[Tuple[str, str], ...] = ()
        self.default_snapshot: Optional["OpSelection"] = None
        self.revision: int = 0

    def publish_locked(self, choices: Dict[str, str]) -> None:
        self.process_choices = dict(choices)
        self.process_map = MappingProxyType(self.process_choices)
        self.process_tuple = tuple(self.process_choices.items())
        self.default_snapshot = OpSelection((), self.process_tuple)

    def ensure_process(self) -> None:
        if self.process_choices is not None:
            return
        with self.lock:
            if self.process_choices is not None:
                return
            choices: Dict[str, str] = {}
            for item in envs.ASTRAI_OPS.split(","):
                item = item.strip()
                if not item:
                    continue
                operation, sep, name = item.partition("=")
                operation = operation.strip()
                if sep and operation in self.operations and name.strip():
                    choices[operation] = name.strip()
                else:
                    logger.warning("ASTRAI_OPS: ignoring invalid entry %r", item)
            if envs.ASTRAI_BATCH_INVARIANT and "attention" not in choices:
                choices["attention"] = "cuda_consistent"
            self.publish_locked(choices)


_state = _RegistryState()


def register_operation(
    operation: str,
    *,
    family: Optional[str] = None,
    backends: Iterable[str] = (),
) -> None:
    """Register an operator name, its optional family, and known backend names."""
    fam = family or operation
    with _state.lock:
        _state.operations.add(operation)
        _state.operations.add(fam)
        _state.family_backends.setdefault(fam, set()).update(backends)


def is_family_backend(family: str, backend_name: str) -> bool:
    return backend_name in _state.family_backends.get(family, ())


def registered_operations() -> Set[str]:
    return set(_state.operations)


def set_op(operation: str, implementation: Optional[str] = None) -> None:
    """Set a soft, process-wide choice; None clears it."""
    if operation not in _state.operations:
        raise ValueError(f"unknown operator family {operation!r}")
    _state.ensure_process()
    with _state.lock:
        choices = dict(_state.process_choices or ())
        if implementation is None:
            choices.pop(operation, None)
        else:
            choices[operation] = implementation
        _state.publish_locked(choices)


def get_process_choices() -> Optional[Dict[str, str]]:
    """Return a copy of the process-wide choices (or None if not yet seeded)."""
    with _state.lock:
        return None if _state.process_choices is None else dict(_state.process_choices)


def reset_process_choices(choices: Optional[Dict[str, str]] = None) -> None:
    """Restore or clear process-wide choices (primarily for test isolation)."""
    with _state.lock:
        if choices is None:
            _state.process_choices = None
            _state.process_map = _EMPTY_MAP
            _state.process_tuple = ()
            _state.default_snapshot = None
        else:
            _state.publish_locked(choices)
        _state.revision += 1


def invalidate_selection_cache() -> None:
    _state.revision += 1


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


@dataclass(frozen=True)
class OpSelection:
    """Immutable snapshot of active operator choices for cross-thread propagation."""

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
    """Own ContextVar-backed operator selection scopes."""

    def __init__(self) -> None:
        self._current: ContextVar[Optional[OpSelection]] = ContextVar(
            "astrai_op_selection", default=None
        )

    def _state(self) -> OpSelection:
        return self._current.get() or OpSelection()

    def resolve(
        self, operation: str, family: Optional[str] = None
    ) -> Tuple[Optional[Any], str]:
        state = self._current.get()
        if state is None:
            _state.ensure_process()
            return _lookup_choice(_EMPTY_MAP, _state.process_map, operation, family)
        if state._process_map is not None:
            proc = state._process_map
        else:
            _state.ensure_process()
            proc = _state.process_map
        return _lookup_choice(state._choices_map, proc, operation, family)

    def snapshot(self) -> OpSelection:
        state = self._current.get()
        if state is None:
            _state.ensure_process()
            assert _state.default_snapshot is not None
            return _state.default_snapshot
        if state.process_choices is None:
            _state.ensure_process()
            return OpSelection(state.choices, _state.process_tuple)
        return state

    @contextmanager
    def scope(self, **choices: Any) -> Generator:
        unknown = choices.keys() - _state.operations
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


def selection_cache_token(
    operation: str, family: Optional[str] = None
) -> Optional[int]:
    choice, _ = op_context.resolve(operation, family)
    return None if choice is not None else _state.revision


# ---------------------------------------------------------------------------
# Concrete, composition-based operator backend dispatcher
# ---------------------------------------------------------------------------


def _always_supported(*_: Any, **__: Any) -> bool:
    return True


def needs_backward(*tensors: Optional[Tensor]) -> bool:
    """Whether autograd is active and any non-None tensor requires gradients."""
    return torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in tensors
    )


class ExplicitSelectionError(RuntimeError):
    """A selected implementation cannot handle this call."""


@dataclass(frozen=True)
class Backend:
    """One named implementation for an operator."""

    name: str
    fn: Callable[..., Any]
    supports: Callable[..., bool] = _always_supported
    auto: bool = True
    aliases: Tuple[str, ...] = ()

    def matches(self, choice: Any) -> bool:
        if isinstance(choice, str):
            return choice == self.name or choice in self.aliases
        return choice is self.fn


class Dispatcher:
    """Concrete operator backend dispatcher (zero subclassing, zero hot-path spec)."""

    def __init__(
        self,
        operation: str,
        backends: Tuple[Backend, ...],
        *,
        family: Optional[str] = None,
        select_fn: Optional[Callable[..., Callable[..., Any]]] = None,
    ) -> None:
        self.operation = operation
        self.family = family or operation
        self.backends = backends
        self._select_fn = select_fn
        names = [n for b in backends for n in (b.name, *b.aliases)]
        register_operation(operation, family=self.family, backends=names)

    def available_names(self) -> Tuple[str, ...]:
        return tuple(backend.name for backend in self.backends)

    def _select_default(
        self, choice: Any, origin: str, *args: Any, **kwargs: Any
    ) -> Callable[..., Any]:
        if choice is not None:
            for backend in self.backends:
                if backend.matches(choice):
                    if backend.supports(*args, **kwargs):
                        return backend.fn
                    if origin in _STRICT_ORIGINS:
                        raise ExplicitSelectionError(
                            f"Explicitly-set {self.operation} implementation "
                            f"{choice!r} cannot handle this call"
                        )
                    break
            else:
                if callable(choice):
                    return choice
                if isinstance(choice, str) and (
                    origin == "context_family"
                    and is_family_backend(self.family, choice)
                ):
                    pass
                elif origin in _STRICT_ORIGINS:
                    available = ", ".join(self.available_names())
                    raise ValueError(
                        f"Unknown {self.operation} implementation: {choice!r}; "
                        f"available: {available}"
                    )

        for backend in self.backends:
            if backend.auto and backend.supports(*args, **kwargs):
                return backend.fn
        raise RuntimeError(f"No backend available for {self.operation}")

    def select(
        self, *args: Any, explicit: Any = None, **kwargs: Any
    ) -> Callable[..., Any]:
        if explicit is not None:
            choice, origin = explicit, "explicit"
        else:
            choice, origin = op_context.resolve(self.operation, self.family)
        if choice == "auto":
            choice, origin = None, "chain"
        if self._select_fn is not None:
            return self._select_fn(choice, origin, *args, **kwargs)
        return self._select_default(choice, origin, *args, **kwargs)


for _name in KERNEL_NAMES:
    _try_load(_name)

__all__ = [
    "Backend",
    "Dispatcher",
    "ExplicitSelectionError",
    "KERNEL_NAMES",
    "OpContext",
    "OpSelection",
    "get_process_choices",
    "invalidate_selection_cache",
    "is_available",
    "is_family_backend",
    "needs_backward",
    "op_backend",
    "op_context",
    "register_operation",
    "registered_operations",
    "require_op",
    "reset_process_choices",
    "selection_cache_token",
    "set_op",
    "snapshot_op_selection",
    "use_op_selection",
]
