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

import asyncio
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from contextvars import copy_context
from functools import wraps
from inspect import (
    Signature,
    isasyncgen,
    isasyncgenfunction,
    isawaitable,
    iscoroutine,
    iscoroutinefunction,
    isgeneratorfunction,
    signature,
)
from typing import Annotated, get_args, get_origin, get_type_hints


class Provider:
    def __init__(self):
        self.dependency_overrides = dict()

    def override(self, dependency: Callable, override: Callable):
        self.dependency_overrides[dependency] = override


class Dependency:
    def __init__(self, callable: Callable):
        self.callable = callable


def Depends(callable: Callable):
    return Dependency(callable)


def _dependencies(function: Callable, sig: Signature) -> dict[str, Callable]:
    """Read markers without resolving unrelated type annotations on ordinary handlers."""
    hints = {}
    if any(
        isinstance(p.annotation, str) and "Annotated" in p.annotation
        for p in sig.parameters.values()
    ):
        hints = get_type_hints(function, include_extras=True)
    dependencies = {}
    for name, param in sig.parameters.items():
        if isinstance(param.default, Dependency):
            dependencies[name] = param.default.callable
            continue
        annotation = hints.get(name, param.annotation)
        if get_origin(annotation) is Annotated:
            for marker in get_args(annotation)[1:]:
                if isinstance(marker, Dependency):
                    dependencies[name] = marker.callable
                    break
    return dependencies


def _bind(function, provider, path, args, kwargs):
    if any(function is ancestor for ancestor in path):
        raise ValueError(f"Circular dependency involving {function!r}")
    sig = signature(function)
    bound = sig.bind_partial(*args, **kwargs)
    missing = {
        name: provider.dependency_overrides.get(dep, dep)
        for name, dep in _dependencies(function, sig).items()
        if name not in bound.arguments
    }
    return bound, missing


def _is_async(function):
    return iscoroutinefunction(function) or iscoroutinefunction(getattr(function, "__call__", None))


def _sync_bind(function, provider, stack, path, *args, **kwargs):
    bound, missing = _bind(function, provider, path, args, kwargs)
    for name, dependency in missing.items():
        if _is_async(dependency) or isasyncgenfunction(dependency):
            raise TypeError(f"Async dependency {name!r} requires an async handler")
        inputs = _sync_bind(dependency, provider, stack, (*path, function))
        value = dependency(*inputs.args, **inputs.kwargs)
        if isawaitable(value) or isasyncgen(value):
            if iscoroutine(value):
                value.close()
            raise TypeError(f"Async dependency {name!r} requires an async handler")
        if isinstance(value, Generator):
            value = stack.enter_context(_managed_dependency(value))
        bound.arguments[name] = value
    return bound


def resolve(function: Callable, provider: Provider, *args, **kwargs):
    with ExitStack() as stack:
        bound = _sync_bind(function, provider, stack, (), *args, **kwargs)
        return bound, stack.pop_all()


@contextmanager
def _managed_dependency(generator: Generator):
    yield from generator


def inject(provider: Provider):
    """Select the dependency scope from the handler, never start a nested event loop."""

    def decorator(function: Callable):
        if _is_async(function):
            return inject_async(provider, function)
        if isasyncgenfunction(function) or isgeneratorfunction(function):
            raise TypeError("Generator functions can provide dependencies but cannot be handlers")

        @wraps(function)
        def wrapper(*args, **kwargs):
            bound, stack = resolve(function, provider, *args, **kwargs)
            with stack:
                return function(*bound.args, **bound.kwargs)

        return wrapper

    return decorator


async def _enter_sync_resource(stack: AsyncExitStack, generator: Generator):
    """Run blocking generator setup and teardown on the same thread and context."""
    loop = asyncio.get_running_loop()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torchsystem-resource")
    stack.callback(worker.shutdown, wait=False)
    scope = ExitStack()
    context = copy_context()

    async def finish(*exc):
        return await loop.run_in_executor(worker, context.run, scope.__exit__, *exc)

    # If setup is cancelled while __enter__ is running, cleanup queues behind it.
    stack.push_async_exit(finish)
    return await loop.run_in_executor(
        worker, context.run, scope.enter_context, _managed_dependency(generator)
    )


async def _async_call(function, provider, stack, path, *args, **kwargs):
    bound, missing = _bind(function, provider, path, args, kwargs)
    for name, dependency in missing.items():
        value = await _async_call(dependency, provider, stack, (*path, function))
        if isasyncgen(value):
            value = await stack.enter_async_context(asynccontextmanager(lambda: value)())
        elif isinstance(value, Generator):
            value = await _enter_sync_resource(stack, value)
        bound.arguments[name] = value

    if _is_async(function) or isasyncgenfunction(function) or isgeneratorfunction(function):
        result = function(*bound.args, **bound.kwargs)
    else:
        result = await asyncio.to_thread(function, *bound.args, **bound.kwargs)
    return await result if isawaitable(result) else result


def inject_async(provider: Provider, function: Callable):
    """Keep the whole dependency graph alive until the awaited handler finishes."""

    @wraps(function)
    async def wrapper(*args, **kwargs):
        async with AsyncExitStack() as stack:
            return await _async_call(function, provider, stack, (), *args, **kwargs)

    return wrapper
