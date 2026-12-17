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


from collections.abc import Callable
from inspect import (
    isasyncgenfunction,
    isgeneratorfunction,
    signature,
)
from threading import RLock
from typing import Any, cast
from weakref import WeakSet

from torchsystem.depends import Depends as Depends
from torchsystem.depends import Provider, _dependencies, inject
from torchsystem.services._delivery import Handlers, Sender, current_sender
from torchsystem.services._handlers import same_handler

# Route changes can originate in a sync handler running in a worker thread.
# Never hold this lock during I/O or handler execution.
_routes = RLock()


def _validate(topic: str):
    if not isinstance(topic, str):
        raise TypeError("Topics must be strings")
    if not topic.strip():
        raise ValueError("Topics cannot be empty")


def _prepare(handler: Callable, provider: Provider) -> Callable:
    target = getattr(handler, "__call__", None)
    if any(isgeneratorfunction(fn) or isasyncgenfunction(fn) for fn in (handler, target)):
        raise TypeError("Subscriber handlers must be regular functions or coroutines")
    try:
        sig = signature(handler)
    except ValueError:
        # Some extension callables do not expose a Python signature.
        return handler
    dependencies = _dependencies(handler, sig)
    bound = sig.bind_partial(object())
    for name in dependencies:
        bound.arguments.setdefault(name, None)
    sig.bind(*bound.args, **bound.kwargs)
    if not dependencies:
        return handler
    bound = inject(provider)(handler)
    setattr(bound, "__pubsub_original__", handler)
    return bound


def _original(handler: Callable) -> Callable:
    # Only unwrap our own injection layer. An outer user decorator using
    # functools.wraps may have copied the marker onto a different wrapper.
    original = getattr(handler, "__pubsub_original__", None)
    if original is not None and getattr(handler, "__wrapped__", None) is original:
        return original
    return handler


class Subscriber(Sender):
    """Group synchronous and asynchronous handlers for exact string topics."""

    def __init__(
        self,
        name: str | None = None,
        *,
        provider: Provider | None = None,
        max_pending: int = 1024,
        max_concurrency: int = 4,
    ):
        super().__init__(max_pending=max_pending)
        if not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.max_concurrency = max_concurrency
        self.name = name
        self.provider = provider or Provider()
        self._publishers = WeakSet[Publisher]()
        self._handlers: dict[str, list[tuple[Callable, Callable]]] = {}

    def _disconnect(self):
        with _routes:
            for publisher in list(self._publishers):
                publisher.unregister(self)
            self._handlers.clear()

    @property
    def dependency_overrides(self) -> dict:
        return self.provider.dependency_overrides

    def override(self, dependency: Callable, implementation: Callable):
        self.provider.override(dependency, implementation)

    def _snapshot(self, topic: str) -> Handlers:
        return tuple((self, fn) for _, fn in self._handlers.get(topic, ()))

    def _refresh(self, topic: str):
        for publisher in self._publishers:
            publisher._refresh(topic)

    def register[F: Callable](self, topic: str, wrapped: F) -> F:
        """Bind a callable once per topic and return its dependency-injected version."""
        return self.subscribe(topic)(wrapped)

    def subscribe[F: Callable](self, *topics: str) -> Callable[[F], F]:
        """Decorate a handler for one or more topics."""
        if not topics:
            raise ValueError("Supply at least one topic")
        for topic in topics:
            _validate(topic)

        def decorate(wrapped: F) -> F:
            with _routes:
                if self._closed:
                    raise RuntimeError("Subscriber is closed")
                # Reuse one injected wrapper across topics, including stacked decorators.
                original = _original(wrapped)
                binding = next(
                    (
                        pair
                        for handlers in self._handlers.values()
                        for pair in handlers
                        if same_handler(pair[0], original)
                    ),
                    None,
                )
                if binding is None:
                    binding = (original, _prepare(original, self.provider))
                for topic in topics:
                    handlers = self._handlers.setdefault(topic, [])
                    if not any(pair is binding for pair in handlers):
                        handlers.append(binding)
                        self._refresh(topic)
                return cast(F, binding[1])

        return decorate

    def unsubscribe(self, topic: str, handler: Callable | None = None) -> None:
        """Remove one handler, or all handlers on this topic, from future deliveries."""
        _validate(topic)
        with _routes:
            original = _original(handler) if handler is not None else None
            remaining = [
                pair
                for pair in self._handlers.get(topic, ())
                if original is not None and not same_handler(pair[0], original)
            ]
            if remaining:
                self._handlers[topic] = remaining
            else:
                self._handlers.pop(topic, None)
            self._refresh(topic)

    def receive(self, message: Any, topic: str) -> None:
        """Queue direct delivery. Nested forwards drain with the originating publisher."""
        _validate(topic)
        with _routes:
            handlers = self._snapshot(topic)
        (current_sender.get() or self)._send(message, topic, handlers)


class Publisher(Sender):
    """Send messages to matching handlers without waiting for external I/O.

    Use a regular or async context manager to drain accepted work on exit.
    """

    def __init__(self, *, max_pending: int = 1024):
        super().__init__(max_pending=max_pending)
        self._subscribers: dict[Subscriber, None] = {}
        self._topics: dict[str, Handlers] = {}

    def _disconnect(self):
        with _routes:
            for subscriber in self._subscribers:
                subscriber._publishers.discard(self)
            self._subscribers.clear()
            self._topics.clear()

    def _refresh(self, topic: str):
        handlers = tuple(fn for sub in self._subscribers for fn in sub._snapshot(topic))
        if handlers:
            self._topics[topic] = handlers
        else:
            self._topics.pop(topic, None)

    def register(self, *subscribers: Subscriber) -> None:
        """Connect subscribers, including any topics they add later."""
        with _routes:
            for subscriber in subscribers:
                if self._closed or subscriber._closed:
                    raise RuntimeError("Cannot register a closed endpoint")
                if subscriber not in self._subscribers:
                    self._subscribers[subscriber] = None
                    subscriber._publishers.add(self)
                    for topic in subscriber._handlers:
                        self._refresh(topic)

    def unregister(self, *subscribers: Subscriber) -> None:
        """Disconnect subscribers without changing already accepted deliveries."""
        with _routes:
            for subscriber in subscribers:
                if subscriber in self._subscribers:
                    del self._subscribers[subscriber]
                    subscriber._publishers.discard(self)
                    for topic in subscriber._handlers:
                        self._refresh(topic)

    def publish(self, message: Any, topic: str) -> None:
        """Queue a snapshot of matching handlers. Raise asyncio.QueueFull on overload."""
        _validate(topic)
        with _routes:
            handlers = self._topics.get(topic, ())
        self._send(message, topic, handlers)
