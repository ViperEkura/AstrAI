"""Base factory with decorator-based registration and strict instantiation."""

import inspect
import sys
from abc import ABC
from typing import (
    Callable,
    Dict,
    ForwardRef,
    Generic,
    List,
    Optional,
    Type,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

T = TypeVar("T")


def _resolve_base_type(
    arg: Union[Type, str, ForwardRef], factory_cls: Type
) -> Optional[Type]:
    """Resolve the generic type-arg T to a concrete class.

    - Concrete class (``BaseFactory[MyBase]``): returned directly.
    - Forward reference (``BaseFactory["MyBase"]``): ``Base["X"]``
      produces a ``ForwardRef("X")`` at class-creation time.  We
      extract the name and evaluate it in the factory module's
      global namespace — the same mechanism ``typing.get_type_hints``
      uses internally.
    """
    if isinstance(arg, type):
        return arg

    if isinstance(arg, str):
        name = arg
    elif isinstance(arg, ForwardRef):
        name = arg.__forward_arg__
    else:
        return None

    mod = sys.modules.get(factory_cls.__module__)
    if mod is None:
        return None
    try:
        return eval(name, vars(mod))  # noqa: S307
    except NameError:
        return None


def _validate_component(component: object, base: Optional[Type]) -> None:
    """Validate that *component* is a subclass of *base* or a callable factory."""
    if isinstance(component, type):
        if base is not None and not issubclass(component, base):
            raise TypeError(f"{component.__name__} must inherit from {base.__name__}")
        return
    if not callable(component):
        raise TypeError(f"{component!r} must be a class or callable factory")


class BaseFactory(ABC, Generic[T]):
    """Generic factory with decorator-based registration.

    Create a factory by subclassing with the desired base type::

        class MyFactory(BaseFactory[MyBase]):
            pass

    Register component classes or factory functions with ``register``::

        @MyFactory.register("custom")
        class CustomComponent(MyBase):
            ...

        obj = MyFactory.create("custom", *args, **kwargs)

    ``create()`` validates the constructor/factory signature without dropping
    arguments. ``create_from_config()`` explicitly selects parameters from a
    broad model configuration.
    """

    _entries: Dict[str, Callable[..., T]]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for orig_base in getattr(cls, "__orig_bases__", ()):
            if get_origin(orig_base) is BaseFactory:
                (arg,) = get_args(orig_base)
                cls._entries = {}
                cls._component_base = _resolve_base_type(arg, cls)
                return

    @classmethod
    def register(cls, name: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator to register a component class or factory function."""

        def decorator(component: Callable[..., T]) -> Callable[..., T]:
            _validate_component(component, cls._component_base)
            if name in cls._entries:
                raise ValueError(f"Component '{name}' is already registered")
            cls._entries[name] = component
            return component

        return decorator

    @classmethod
    def create(cls, name: str, *args, **kwargs) -> T:
        """Instantiate with Python's normal signature validation."""
        component = cls.get_component_class(name)
        inspect.signature(component).bind(*args, **kwargs)
        instance = component(*args, **kwargs)
        if cls._component_base is not None and not isinstance(
            instance, cls._component_base
        ):
            raise TypeError(
                f"Factory '{name}' must return {cls._component_base.__name__}, "
                f"got {type(instance).__name__}"
            )
        return instance

    @classmethod
    def create_from_config(cls, name: str, config: Dict, **explicit) -> T:
        """Map a broad model config to one registered component's parameters."""
        component_cls = cls.get_component_class(name)
        sig = inspect.signature(component_cls)
        valid = set(sig.parameters)
        kwargs = {key: value for key, value in config.items() if key in valid}
        kwargs.update(explicit)
        return cls.create(name, **kwargs)

    @classmethod
    def get_component_class(cls, name: str) -> Type[T]:
        """Get the registered component class without instantiating it."""
        entry = cls._entries.get(name)
        if entry is None:
            raise ValueError(
                f"Unknown component: '{name}'. Supported types: {sorted(cls._entries)}"
            )
        return entry

    @classmethod
    def list_registered(cls) -> List[str]:
        """List all registered component names."""
        return sorted(cls._entries)

    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if a component name is registered."""
        return name in cls._entries
