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
from contextvars import ContextVar
from typing import Any, cast

from torch import compile as compile
from torch.nn import Module

from torchsystem.context import Context as Context
from torchsystem.depends import Depends as Depends
from torchsystem.depends import Provider, inject
from torchsystem.domain import Aggregate

_current_context: ContextVar[Context | None] = ContextVar("torchsystem_context", default=None)


def current_context() -> Context:
    """Use Depends(current_context) inside a step to access the active execution target."""
    context = _current_context.get()
    if context is None:
        raise RuntimeError("This step requires an execution context")
    return context


class Compiler[T]:
    """Build a model with injected steps, then prepare it for an optional execution target."""

    def __init__(self, context: Context | None = None, *, provider: Provider | None = None) -> None:
        self.steps: list[Callable[..., Any]] = []
        self.provider = provider or Provider()
        self.context = context

    @property
    def dependency_overrides(self) -> dict[Callable, Callable]:
        return self.provider.dependency_overrides

    def override(self, dependency: Callable, implementation: Callable) -> None:
        self.provider.override(dependency, implementation)

    def step[Function: Callable](self, callable: Function) -> Function:
        """Register a build step. A tuple result supplies positional inputs to the next step."""
        injected = inject(self.provider)(callable)
        self.steps.append(injected)
        return cast(Function, injected)

    def compile(self, *arguments: Any, context: Context | None = None, **keywords: Any) -> T:
        """Run the pipeline and apply the per-call or compiler target to its final result.

        With no steps, pass a single model directly. Without a context the pipeline owns
        all preparation, including device placement and any graph compilation.
        """
        target = context if context is not None else self.context
        if target is not None:
            target.validate()
        token = _current_context.set(target)
        try:
            if self.steps:
                result = self.steps[0](*arguments, **keywords)
                for step in self.steps[1:]:
                    result = step(*result) if isinstance(result, tuple) else step(result)
            elif len(arguments) == 1 and not keywords:
                result = arguments[0]
            else:
                raise TypeError("A compiler without steps expects a single model")

            if target is not None:
                if isinstance(result, Aggregate):
                    result.prepare(target)
                elif isinstance(result, Module):
                    result = target.wrap(result.to(target.device))
                else:
                    raise TypeError("The final step must return an Aggregate or torch.nn.Module")
            return cast(T, result)
        finally:
            _current_context.reset(token)
