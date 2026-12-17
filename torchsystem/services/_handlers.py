"""Callable identity shared by the two messaging systems."""

from collections.abc import Callable
from inspect import isbuiltin, ismethod


def same_handler(left: Callable, right: Callable) -> bool:
    if isbuiltin(left) and isbuiltin(right):
        return left == right
    return left is right or (
        ismethod(left)
        and ismethod(right)
        and left.__self__ is right.__self__
        and left.__func__ is right.__func__
    )
