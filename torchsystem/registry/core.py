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


from copy import deepcopy
from enum import Enum
from functools import wraps
from inspect import Parameter, signature
from json import dumps
from pathlib import PurePath
from typing import Any

import torch


def cls_signature(
    cls: type, excluded_args: list[int] | None = None, excluded_kwargs: set[str] | None = None
):
    result = {}
    for index, (key, parameter) in enumerate(signature(cls).parameters.items()):
        if index in (excluded_args or ()) or key in (excluded_kwargs or ()):
            continue
        annotation = parameter.annotation
        result[key] = (
            "Any"
            if annotation is Parameter.empty
            else getattr(annotation, "__name__", str(annotation))
        )
    return result


def _explicit(value):
    """Keep the original, caller-supplied metadata for display and legacy hashes."""
    if hasattr(value, "__model__arguments__"):
        name = getattr(value, "__model__name__", type(value).__name__)
        arguments = value.__model__arguments__
        return {"name": name, "arguments": arguments} if arguments else name
    if isinstance(value, dict):
        return {key: _explicit(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_explicit(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_explicit(item) for item in value)
    return value


def qualified_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def normalize(value: Any) -> Any:
    """Produce an unambiguous JSON representation without repr or object addresses."""
    if hasattr(value, "__model_config__"):
        return [
            "model",
            qualified_name(type(value)),
            getattr(value, "__model__name__", None),
            value.__model_config__,
        ]
    if isinstance(value, Enum):
        return ["enum", qualified_name(type(value)), value.name]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (torch.device, torch.dtype, PurePath)):
        return [qualified_name(type(value)), str(value)]
    if isinstance(value, dict):
        pairs = [[normalize(k), normalize(v)] for k, v in value.items()]
        return ["dict", sorted(pairs, key=dumps)]
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [normalize(item) for item in value]
        if isinstance(value, (set, frozenset)):
            items.sort(key=dumps)
        return [type(value).__name__, items]
    raise TypeError(
        f"Unsupported configuration type {qualified_name(type(value))}. "
        "Register its class or exclude the argument."
    )


def cls_override_init(
    cls: type,
    excluded_args: list[int] | None = None,
    excluded_kwargs: set[str] | None = None,
    name: str | None = None,
):
    init = getattr(cls, "__init__")
    sig = signature(cls)
    excluded = set(excluded_kwargs or ())
    excluded.update(key for i, key in enumerate(sig.parameters) if i in (excluded_args or ()))
    options = (name or cls.__name__, frozenset(excluded))
    previous = getattr(vars(cls).get("__init__"), "__torchsystem_registration__", None)
    if previous is not None:
        if previous != options:
            raise ValueError(f"Conflicting registration for {qualified_name(cls)}")
        return cls

    @wraps(init)
    def init_wrapper(obj, *args, **kwargs):
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        config = {}
        for key, value in bound.arguments.items():
            if key in excluded:
                continue
            if sig.parameters[key].kind == Parameter.VAR_KEYWORD:
                value = {k: v for k, v in value.items() if k not in excluded}
            config[key] = value
        # Preserve keyword order for callers looking up pre-v2 checkpoint filenames.
        explicit = {
            key: _explicit(value)
            for key, value in sig.bind_partial(*args).arguments.items()
            if key not in excluded
        }
        explicit.update({k: _explicit(v) for k, v in kwargs.items() if k not in excluded})
        snapshot = normalize(config)
        metadata = deepcopy(explicit)
        init(obj, *args, **kwargs)
        setattr(obj, "__model__arguments__", metadata)
        setattr(obj, "__model_config__", snapshot)
        if name:
            setattr(obj, "__model__name__", name)

    setattr(init_wrapper, "__torchsystem_registration__", options)
    setattr(cls, "__init__", init_wrapper)
    return cls
