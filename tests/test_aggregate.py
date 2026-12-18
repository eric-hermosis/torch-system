from unittest.mock import Mock

from torchsystem.domain import Aggregate

mock = Mock()


class Model(Aggregate):
    def __init__(self):
        super().__init__()
        self.epoch = 0

    def onepoch(self):
        mock()


def test_onepoch():
    model = Model()
    model.epoch = 5
    assert mock.call_count == 1
    assert model.epoch == 5


def test_identity_is_assigned_once():
    import pytest

    model = Model()
    assert not model.is_initialized()
    with pytest.raises(ValueError):
        _ = model.id
    model.initialize(0)
    assert model.is_initialized()
    with pytest.raises(ValueError):
        model.initialize(1)
    assert model.id == 0


def test_phase_propagates_to_children():
    model = Model()
    model.child = Model()
    model.phase = "evaluation"
    assert model.phase == model.child.phase == "evaluation"
    model.phase = "train"
    assert model.phase == model.child.phase == "train"
