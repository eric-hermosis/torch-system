from typing import Sequence

from torchsystem import Depends
from torchsystem.services import Consumer, Producer, event


@event
class ModelTrained:
    metrics: Sequence


@event
class ModelEvaluated:
    metrics: Sequence


@event
class ModelDeployed:
    pass


consumer = Consumer()


def getdb():
    pass


@consumer.handler
def on_model_iterated(event: ModelTrained | ModelEvaluated, db=Depends(getdb)):
    db.append(event.metrics)


@consumer.handler
def on_model_deployed(event: ModelDeployed, db=Depends(getdb)):
    db.clear()


db = []


def test_consumer():
    db.clear()
    consumer.override(getdb, lambda: db)

    producer = Producer()
    producer.register(consumer)

    producer.dispatch(ModelTrained([1, 2, 3]))
    producer.dispatch(ModelEvaluated([4, 5, 6]))

    assert db == [[1, 2, 3], [4, 5, 6]]

    producer.dispatch(ModelDeployed())

    assert db == []


def test_same_name_events_are_distinct():
    bus = Consumer(generator=lambda name: "same")
    first = type("Finished", (), {})
    second = type("Finished", (), {})
    calls = []
    bus.register(first, lambda message: calls.append("first"))
    bus.register(second, lambda message: calls.append("second"))
    bus.consume(first())
    assert calls == ["first"]
    assert bus.types["same"] == (first, second)
    bus.unregister(first)
    assert bus.types["same"] is second


def test_string_union_and_parameterized_events():
    bus = Consumer()
    calls = []

    @bus.handler
    def handle(message: "ModelTrained | list[int] | list[str]", db=Depends(getdb)):
        db.append(message)

    bus.override(getdb, lambda: calls)
    bus.consume([1])
    bus.consume(ModelTrained([]))
    handle(["a"])
    assert calls == [[1], ModelTrained([]), ["a"]]


def test_invalid_event_handlers():
    import pytest

    bus = Consumer()
    with pytest.raises(TypeError, match="positional"):
        bus.handler(lambda: None)
    with pytest.raises(TypeError, match="concrete"):
        bus.handler(lambda message: None)
    with pytest.raises(TypeError, match="Cannot resolve"):

        @bus.handler
        def missing(message: "Unresolved"): ...  # noqa: F821


def test_rejects_async_handlers_before_registering_any_routes():
    import pytest

    bus = Consumer()

    async def coroutine(message: ModelTrained): ...

    async def stream(message: ModelTrained):
        yield message

    class AsyncSink:
        async def __call__(self, message: ModelTrained): ...

    for handler in (coroutine, stream, AsyncSink()):
        with pytest.raises(TypeError, match="synchronous"):
            bus.register(ModelTrained | ModelEvaluated, handler)
        with pytest.raises(TypeError, match="synchronous"):
            bus.handler(handler)

    assert not bus.handlers


def test_sync_function_returning_coroutine_rolls_back():
    import pytest

    calls = []

    def resource():
        try:
            yield 1
        except TypeError:
            calls.append("rollback")
            raise
        else:
            calls.append("commit")

    async def operation():
        calls.append("unexpected")

    bus = Consumer()

    @bus.handler
    def handler(message: ModelTrained, value=Depends(resource)):
        return operation()

    with pytest.raises(TypeError, match="synchronous"):
        bus.consume(ModelTrained([]))
    assert calls == ["rollback"]


def test_duplicate_registration_and_unregistration():
    calls = []
    bus, producer = Consumer(), Producer()
    producer.register(bus, bus)
    producer.register(bus)

    def record(message: ModelTrained):
        calls.append(message)

    bound = bus.handler(record)
    assert bus.register(ModelTrained, record) is bound
    assert bus.register(ModelTrained | ModelEvaluated, bound) is bound
    assert bus.handler(bound) is bound
    producer.dispatch(ModelTrained([1]))
    bus.unregister(ModelTrained, record)
    producer.dispatch(ModelTrained([2]))
    producer.dispatch(ModelEvaluated([3]))
    bus.unregister(ModelEvaluated, bound)
    producer.dispatch(ModelEvaluated([4]))
    assert calls == [ModelTrained([1]), ModelEvaluated([3])]
    assert not bus.handlers
    assert not bus.types


def test_bound_methods_are_deduplicated_by_instance():
    class Sink:
        def __init__(self):
            self.seen = []

        def record(self, message: int):
            self.seen.append(message)

    first, second = Sink(), Sink()
    consumer = Consumer()
    consumer.handler(first.record)
    consumer.handler(first.record)
    consumer.handler(second.record)
    consumer.register(int, first.seen.append)
    consumer.register(int, first.seen.append)
    consumer.consume(1)
    consumer.unregister(int, first.record)
    consumer.unregister(int, first.seen.append)
    consumer.consume(2)
    assert first.seen == [1, 1]
    assert second.seen == [1, 2]


def test_dispatch_snapshots_all_consumers_before_first_handler():
    producer = Producer()
    first, second, late = Consumer(), Consumer(), Consumer()
    producer.register(first, second)
    calls = []

    @first.handler
    def change(message: int):
        calls.append(("first", message))
        first.register(int, added)
        second.unregister(int)
        second.register(int, added)
        producer.unregister(second, second)
        producer.register(late)

    def added(message):
        calls.append(("added", message))

    second.register(int, lambda value: calls.append(("second", value)))
    late.register(int, lambda value: calls.append(("late", value)))

    producer.dispatch(1)
    assert calls == [("first", 1), ("second", 1)]
    producer.dispatch(2)
    assert calls[2:] == [("first", 2), ("added", 2), ("late", 2)]


def test_direct_consume_uses_snapshot_and_nested_dispatch_sees_changes():
    consumer = Consumer()
    calls = []

    @consumer.handler
    def forward(value: int):
        consumer.register(int, calls.append)
        if value == 1:
            consumer.consume(2)

    consumer.consume(1)
    assert calls == [2]


def test_fail_fast_in_registration_order():
    import pytest

    first, second = Consumer(), Consumer()
    producer = Producer()
    producer.register(first, second)
    calls = []
    failure = RuntimeError("training stopped")

    @first.handler
    def before(value: int):
        calls.append("before")

    @first.handler
    def stop(value: int):
        calls.append("stop")
        raise failure

    first.register(int, lambda value: calls.append("after"))
    second.register(int, lambda value: calls.append("second"))
    with pytest.raises(RuntimeError) as exc:
        producer.dispatch(1)
    assert exc.value is failure
    assert calls == ["before", "stop"]


def test_reconnecting_decorated_handler_preserves_identity_and_provider():
    first = Consumer()
    second = Consumer()
    first.override(getdb, lambda: "first")
    second.dependency_overrides[getdb] = lambda: "second"
    calls = []

    def record(value: int, source=Depends(getdb)):
        calls.append((source, value))

    decorated = first.handler(record)
    first.unregister(int)
    first.register(int, decorated)
    first.register(int, record)
    first.consume(1)
    second.register(int, decorated)
    second.register(int, record)
    second.consume(2)
    second.unregister(int, decorated)
    second.consume(3)
    assert calls == [("first", 1), ("second", 2)]


def test_returned_async_generator_is_rejected():
    import pytest

    async def stream():
        yield 1

    bus = Consumer()
    bus.register(int, lambda message: stream())
    with pytest.raises(TypeError, match="synchronous"):
        bus.consume(1)
