"""Declarative operator dispatch with uniform capability and selection rules."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Generic, Optional, Tuple, TypeVar

import torch
from torch import Tensor

from astrai.extension.runtime.context import (
    is_family_backend,
    op_context,
    register_operation,
)

_STRICT_ORIGINS = frozenset(("explicit", "context", "context_family"))


def _always_supported(*_: Any, **__: Any) -> bool:
    return True


def needs_backward(*tensors: Optional[Tensor]) -> bool:
    """Whether autograd is active and any non-None tensor requires gradients."""
    return torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in tensors
    )


@dataclass(frozen=True)
class OpSpec(ABC):
    """Immutable metadata needed to decide one forward call."""

    device: torch.device
    dtype: torch.dtype
    phase: str
    needs_backward: bool

    @property
    @abstractmethod
    def operation(self) -> str:
        """The operation whose call this specification describes."""


class ExplicitSelectionError(RuntimeError):
    """A selected implementation cannot handle this call."""


@dataclass(frozen=True)
class Backend:
    """One named implementation for an operator.

    ``supports`` is called as ``supports(spec, *args, **kwargs)`` and returns
    whether this backend can safely execute the call. ``auto=False`` keeps a
    backend selectable explicitly without participating in the default fallback
    chain.
    """

    name: str
    fn: Any
    supports: Callable[..., bool] = _always_supported
    auto: bool = True
    aliases: Tuple[str, ...] = ()

    def matches(self, choice: Any) -> bool:
        if isinstance(choice, str):
            return choice == self.name or choice in self.aliases
        return choice is self.fn


def _invoke_supports_call(
    supports: Callable[..., bool],
    spec: OpSpec,
    args: Tuple[Any, ...],
    kwargs: dict[str, Any],
) -> bool:
    """Invoke a custom callable's ``supports_call`` hook with spec or raw args."""
    sig = inspect.signature(supports)
    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if not has_varargs and len(positional) == 1:
        return bool(supports(spec))
    return bool(supports(*args, **kwargs))


SpecT = TypeVar("SpecT", bound=OpSpec)


class OpDispatcher(Generic[SpecT], ABC):
    """Resolve an active choice once, then select from declarative backends."""

    family: Optional[str] = None
    backends: Tuple[Backend, ...] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        op = cls.__dict__.get("operation")
        if isinstance(op, str):
            fam = cls.__dict__.get("family") or op
            names = []
            for backend in getattr(cls, "backends", ()):
                names.append(backend.name)
                names.extend(backend.aliases)
            register_operation(op, family=fam, backends=names)

    @property
    @abstractmethod
    def operation(self) -> str:
        """Context key for this operation."""

    def effective_family(self) -> str:
        return self.family or self.operation

    def available_names(self) -> Tuple[str, ...]:
        return tuple(backend.name for backend in self.backends)

    @abstractmethod
    def build_spec(self, *args: Any, **kwargs: Any) -> SpecT:
        """Capture call metadata without retaining tensors in the spec."""

    def select(
        self, spec: SpecT, choice: Any, origin: str, *args: Any, **kwargs: Any
    ) -> Any:
        """Select one backend using declarative capability rules."""
        if not self.backends:
            raise NotImplementedError(
                f"{type(self).__name__} must define backends or override select()"
            )
        if choice is not None:
            for backend in self.backends:
                if backend.matches(choice):
                    if backend.supports(spec, *args, **kwargs):
                        return backend.fn
                    if origin in _STRICT_ORIGINS:
                        raise ExplicitSelectionError(
                            f"Explicitly-set {self.operation} implementation "
                            f"{choice!r} cannot handle this call"
                        )
                    break
            else:
                if callable(choice):
                    supports = getattr(choice, "supports_call", None)
                    if supports is None or _invoke_supports_call(
                        supports, spec, args, kwargs
                    ):
                        return choice
                    if origin in _STRICT_ORIGINS:
                        raise ExplicitSelectionError(
                            f"Explicitly-set {self.operation} implementation "
                            "cannot handle this call"
                        )
                elif isinstance(choice, str):
                    family = self.effective_family()
                    if origin == "context_family" and is_family_backend(family, choice):
                        pass
                    elif origin in _STRICT_ORIGINS:
                        available = ", ".join(self.available_names())
                        raise ValueError(
                            f"Unknown {self.operation} implementation: {choice!r}; "
                            f"available: {available}"
                        )
                elif origin in _STRICT_ORIGINS:
                    available = ", ".join(self.available_names())
                    raise ValueError(
                        f"Unknown {self.operation} implementation: {choice!r}; "
                        f"available: {available}"
                    )

        for backend in self.backends:
            if backend.auto and backend.supports(spec, *args, **kwargs):
                return backend.fn
        raise RuntimeError(f"No backend available for {self.operation}")

    def dispatch(self, *args: Any, explicit: Any = None, **kwargs: Any) -> Any:
        spec = self.build_spec(*args, **kwargs)
        if explicit is not None:
            choice, origin = explicit, "explicit"
        else:
            choice, origin = op_context.resolve(self.operation, self.effective_family())
        if isinstance(choice, str) and choice == "auto":
            choice, origin = None, "chain"
        return self.select(spec, choice, origin, *args, **kwargs)
