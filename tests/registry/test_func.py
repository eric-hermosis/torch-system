from torchsystem.registry import register
from torchsystem.registry.accessors import (
    getarguments,
    gethash,
    getmetadata,
    getname,
    sethash,
    setname,
)


@register
class Model:
    def __init__(self, x: int, y: float, z, t: str = "5"):
        self.x = x
        self.y = y
        self.z = z
        self.t = t

    def params(self):
        return self.x, self.y, self.z, self.t


@register("Criterion")
class Loss:
    def __init__(self, x: int, y: float, z, t: str = "5"):
        self.x = x
        self.y = y
        self.z = z
        self.t = t


class Optimizer:
    def __init__(self, x: int, y: float, z, t: str = "5"):
        self.x = x
        self.y = y
        self.z = z
        self.t = t


def test_registration():
    model = Model(1, 2.0, "3")
    assert getname(model) == "Model"
    assert getarguments(model) == {"x": 1, "y": 2.0, "z": "3"}
    assert gethash(model, version=1) == "b12461be073bff9f5847f3f423767aa2"

    assert model.params() == (1, 2.0, "3", "5")

    loss = Loss(1, 2.0, "3")
    assert getname(loss) == "Criterion"
    assert getarguments(loss) == {"x": 1, "y": 2.0, "z": "3"}
    assert gethash(loss) != gethash(model)

    register(Optimizer, excluded_args=[0])
    optimizer = Optimizer(1, 2.0, "3")
    assert getname(optimizer) == "Optimizer"
    assert getarguments(optimizer) == {"y": 2.0, "z": "3"}

    fingerprint = gethash(model)
    setname(model)
    sethash(model)
    assert getmetadata(model) == {
        "name": "Model",
        "hash": fingerprint,
        "arguments": {"x": 1, "y": 2.0, "z": "3"},
    }


def test_canonical_hash_and_metadata_snapshot():
    from pathlib import Path

    import torch

    values = {"path": Path("weights"), "device": torch.device("cpu"), "dtype": torch.float32}
    model = Model(1, 2.0, values)
    expected = gethash(model)
    assert expected.startswith("v2-")
    assert expected == gethash(Model(z=dict(reversed(values.items())), y=2.0, x=1, t="5"))
    assert expected != gethash(Model(1, 2.0, values, "6"))
    getarguments(model)["z"].clear()
    values.clear()
    assert getarguments(model)["z"]["dtype"] == torch.float32
    assert gethash(model) == expected


def test_repeated_registration_preserves_signature_and_metadata():
    from inspect import signature

    import pytest

    class Item:
        def __init__(self, x, y, z): ...

    original = signature(Item)
    register(Item, excluded_args=[0])
    wrapper = Item.__init__
    register(Item, excluded_kwargs={"x"})
    assert Item.__init__ is wrapper
    assert original == signature(Item)
    assert getarguments(Item(1, 2, 3)) == {"y": 2, "z": 3}
    assert gethash(Item(x=4, y=2, z=3)) == gethash(Item(1, 2, 3))
    with pytest.raises(ValueError, match="Conflicting"):
        register(Item)


def test_qualified_class_identity_and_nested_defaults():
    def make(module):
        return register(type("Child", (), {"__module__": module}))

    first, second = make("one"), make("two")
    assert gethash(first()) != gethash(second())
    assert gethash(Model(1, 2, first())) != gethash(Model(1, 2, second()))
    assert gethash(Model(1, 2, Loss(1, 2, 3))) == gethash(Model(1, 2, Loss(1, 2, 3, "5")))


def test_registry_has_no_deserialization_side_effects():
    import pytest
    from torch import nn, serialization

    from torchsystem.registry import Registry

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()

    before = serialization.get_safe_globals()
    registry = Registry()
    registry.register(Layer)
    registry.register(Layer)
    registry.register("named")(type("Named", (nn.Module,), {}))
    assert serialization.get_safe_globals() == before
    with pytest.raises(ValueError, match="already in use"):
        registry.register("Layer")(Model)
    assert registry.get("Layer") is Layer


def test_variadic_and_unsupported_arguments():
    import pytest

    @register(None, excluded_kwargs={"resource"})
    class Settings:
        def __init__(self, *layers, **options): ...

    settings = Settings(1, 2, 3, resource=object(), labels={"a", "b"})
    assert getarguments(settings) == {"layers": (1, 2, 3), "labels": {"a", "b"}}
    assert gethash(settings) == gethash(Settings(1, 2, 3, labels={"b", "a"}))
    assert gethash(settings) != gethash(Settings(1, 2, 4, labels={"b", "a"}))
    with pytest.raises(TypeError, match="exclude"):
        Settings(unknown=object())
