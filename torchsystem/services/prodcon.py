# Copyright 2024 Eric Hermosis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You can obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# This software is distributed "AS IS," without warranties or conditions.
# See the License for specific terms.
#
# For inquiries, visit: eric-m-cardozo.github.io/TorchSystem/


from dataclasses import dataclass
from functools import wraps
from inspect import (
    isasyncgen,
    isasyncgenfunction,
    isawaitable,
    iscoroutine,
    iscoroutinefunction,
    isgeneratorfunction,
    isroutine,
    signature,
    unwrap,
)
from re import sub
from types import UnionType
from typing import Any, Callable, Union, get_args, get_origin, get_type_hints

from torchsystem.depends import Depends as Depends
from torchsystem.depends import Provider, resolve
from torchsystem.services._handlers import same_handler


def _event_types(annotation: Any) -> tuple[type, ...]:
    annotations = (
        get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)
    )
    types = tuple(dict.fromkeys(get_origin(item) or item for item in annotations))
    for cls in types:
        if not isinstance(cls, type) or cls is Any:
            raise TypeError(f"Expected a concrete event type, got {cls!r}")
    return types


def _bind(handler: Callable, provider: Provider) -> Callable:
    for target in (handler, getattr(handler, "__call__", None)):
        if iscoroutinefunction(target) or isasyncgenfunction(target) or isgeneratorfunction(target):
            raise TypeError(
                "ProdCon requires synchronous handlers. Use Pub/Sub for async handlers."
            )

    @wraps(handler)
    def call(*args, **kwargs):
        bound, stack = resolve(handler, provider, *args, **kwargs)
        with stack:
            result = handler(*bound.args, **bound.kwargs)
            # A regular function can still return a coroutine. Fail before committing resources.
            if isawaitable(result) or isasyncgen(result):
                if iscoroutine(result):
                    result.close()
                raise TypeError("ProdCon handlers must be synchronous")
            return result

    # A decorated handler can be disconnected and later attached to another
    # consumer. Bind its original function to the receiving provider just once.
    setattr(call, "__prodcon_original__", handler)
    return call


def _original(handler: Callable) -> Callable:
    return getattr(handler, "__prodcon_original__", handler)


def _matches(bound: Callable, handler: Callable) -> bool:
    return bound is handler or same_handler(_original(bound), _original(handler))


class Consumer:
    """Handle synchronous events by exact runtime type, in registration order."""

    def __init__(
        self,
        name: str | None = None,
        *,
        provider: Provider | None = None,
        generator: Callable[[str], str] = lambda name: sub(r"(?<!^)(?=[A-Z])", "-", name).lower(),
    ):
        self.name = name
        self.handlers = dict[type, list[Callable[[Any], None]]]()
        self.generator = generator
        self.provider = provider or Provider()

    @property
    def types(self) -> dict[str, type | tuple[type, ...]]:
        """Describe routes by name. Colliding names retain all classes in registration order."""
        groups: dict[str, list[type]] = {}
        for cls in self.handlers:
            groups.setdefault(self.generator(cls.__name__), []).append(cls)
        return {key: group[0] if len(group) == 1 else tuple(group) for key, group in groups.items()}

    @property
    def dependency_overrides(self) -> dict:
        """Return this consumer's dependency overrides."""
        return self.provider.dependency_overrides

    def override(self, dependency: Callable, implementation: Callable):
        """Replace a dependency for future handler calls."""
        self.provider.override(dependency, implementation)

    def register(self, annotation: Any, handler: Callable[..., None]) -> Callable[..., None]:
        """Register once per event type. Return the same injected callable on repeat registration."""
        types = _event_types(annotation)
        bound = next(
            (fn for handlers in self.handlers.values() for fn in handlers if _matches(fn, handler)),
            None,
        )
        if bound is None:
            bound = _bind(_original(handler), self.provider)
        for cls in types:
            handlers = self.handlers.setdefault(cls, [])
            if bound not in handlers:
                handlers.append(bound)
        return bound

    def unregister(self, annotation: Any, handler: Callable | None = None) -> None:
        """Remove a handler or all handlers for a type or union. Missing routes are ignored."""
        for cls in _event_types(annotation):
            handlers = self.handlers.get(cls, [])
            if handler is not None:
                handlers = [fn for fn in handlers if not _matches(fn, handler)]
            if handler is None or not handlers:
                self.handlers.pop(cls, None)
            else:
                self.handlers[cls] = handlers

    def handler(self, wrapped: Callable[..., None]) -> Callable[..., None]:
        """Register a handler by the type of its first positional parameter."""
        try:
            parameter = next(iter(signature(wrapped).parameters.values()), None)
            if parameter is None or parameter.kind not in (
                parameter.POSITIONAL_ONLY,
                parameter.POSITIONAL_OR_KEYWORD,
            ):
                raise TypeError("An event handler needs a positional event parameter")
            target = unwrap(wrapped)
            if not isroutine(target):
                target = target.__call__
            annotation = get_type_hints(target).get(parameter.name)
        except NameError as exc:
            raise TypeError(f"Cannot resolve annotations for {wrapped!r}: {exc}") from exc
        return self.register(annotation, wrapped)

    def _snapshot(self, message: Any) -> tuple[Callable, ...]:
        return tuple(self.handlers.get(type(message), ()))

    def consume(self, message: Any) -> None:
        """Run matching handlers synchronously. The first exception stops delivery."""
        for handler in self._snapshot(message):
            handler(message)


class Producer:
    """Dispatch internal events synchronously to consumers in registration order."""

    def __init__(self):
        self.consumers = list[Consumer]()

    def register(self, *consumers: Consumer) -> None:
        """Connect each consumer instance once."""
        for consumer in consumers:
            if not any(existing is consumer for existing in self.consumers):
                self.consumers.append(consumer)

    def unregister(self, *consumers: Consumer) -> None:
        """Disconnect consumers from future dispatches."""
        self.consumers[:] = [
            existing
            for existing in self.consumers
            if not any(existing is consumer for consumer in consumers)
        ]

    def dispatch(self, message: Any) -> None:
        """Capture all routes before invoking user code, including those of later consumers."""
        routes = [consumer._snapshot(message) for consumer in self.consumers]
        for handlers in routes:
            for handler in handlers:
                handler(message)


def event(cls: type):
    """Create a slotted dataclass for an in-process event."""
    return dataclass(slots=True)(cls)
