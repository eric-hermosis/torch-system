import asyncio
from threading import Event, get_ident

import pytest

from torchsystem import Depends
from torchsystem.services import Publisher, Subscriber


def test_sync_script_queues_mixed_handlers_and_drains_on_exit():
    started = Event()
    release = Event()
    sync, asynchronous = [], []
    subscriber = Subscriber()
    caller = get_ident()

    @subscriber.subscribe("loss")
    def write_db(value):
        started.set()
        assert release.wait(5)
        sync.append((value, get_ident()))

    @subscriber.subscribe("loss")
    async def write_queue(value):
        await asyncio.sleep(0)
        asynchronous.append(value)

    with Publisher() as publisher:
        publisher.register(subscriber, subscriber)
        assert publisher.publish(1, "loss") is None
        try:
            assert started.wait(5)
            assert not sync
            publisher.publish(2, "loss")
        finally:
            release.set()
    assert sorted(v for v, _ in sync) == sorted(asynchronous) == [1, 2]
    assert all(thread != caller for _, thread in sync)
    publisher.close()
    with pytest.raises(RuntimeError, match="closed"):
        publisher.publish(3, "loss")


def test_async_application_uses_current_loop_and_offloads_sync_io():
    async def run():
        subscriber = Subscriber()
        publisher = Publisher(max_pending=1)
        publisher.register(subscriber)
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        gate = Event()
        results = []

        @subscriber.subscribe("db")
        def blocking(value):
            assert gate.wait(5)
            results.append(value)

        @subscriber.subscribe("db")
        async def nonblocking(value):
            assert asyncio.get_running_loop() is loop
            done.set()

        async with publisher:
            publisher.publish(1, "db")
            with pytest.raises(asyncio.QueueFull):
                publisher.publish(2, "db")
            with pytest.raises(RuntimeError, match="drain"):
                publisher.flush()
            try:
                await asyncio.wait_for(done.wait(), 3)
                assert results == []
            finally:
                gate.set()
            await publisher.drain()
            assert results == [1]
            publisher.publish(3, "db")
        assert results == [1, 3]

    asyncio.run(run())


def test_callbacks_can_change_routes_without_changing_accepted_deliveries():
    async def run():
        subscriber, late = Subscriber(), Subscriber()
        calls = []
        async with Publisher() as publisher:
            publisher.register(subscriber)
            late.register("topic", calls.append)

            @subscriber.subscribe("topic", "topic")
            async def change(value):
                calls.append(value)
                publisher.unregister(subscriber, subscriber)
                publisher.register(late)

            subscriber.register("topic", change)
            publisher.publish("first", "topic")
            publisher.publish("second", "topic")
            await publisher.drain()
            publisher.publish("third", "topic")
            publisher.publish("ignored", "other")

        assert sorted(calls[:2]) == ["first", "second"]
        assert calls[2:] == ["third"]

    asyncio.run(run())


def test_multiple_publishers_and_unsubscribe():
    calls = []
    subscriber = Subscriber()

    class Sink:
        def send(self, message):
            calls.append(message)

    sink = Sink()
    with Publisher() as first, Publisher() as second:
        first.register(subscriber)
        subscriber.register("topic", sink.send)
        subscriber.register("topic", sink.send)
        second.register(subscriber)
        first.publish(1, "topic")
        first.flush()
        first.unregister(subscriber)
        first.publish(2, "topic")
        second.publish(3, "topic")
        subscriber.unsubscribe("topic", sink.send)
        second.publish(4, "topic")
        subscriber.register("topic", sink.send)
        subscriber.unsubscribe("topic")
        second.publish(5, "topic")
    assert calls == [1, 3]


def test_direct_calls_and_nested_forwarding_share_injection():
    subscriber = Subscriber()
    db = []

    def database():
        raise AssertionError("missing override")

    subscriber.override(database, lambda: db)
    assert database in subscriber.dependency_overrides

    @subscriber.subscribe("metric")
    def deliver(metric):
        subscriber.receive(metric["value"], metric["name"])

    @subscriber.subscribe("loss", "accuracy", "loss")
    def store_metric(metric, metrics=Depends(database)):
        metrics.append(metric)

    store_metric(0.1)
    with Publisher() as publisher:
        publisher.register(subscriber)
        publisher.publish({"value": 0.9, "name": "accuracy"}, "metric")
    subscriber.unsubscribe("accuracy", store_metric)
    with subscriber:
        subscriber.receive(0.7, "accuracy")
        subscriber.receive(0.5, "loss")
    assert db == [0.1, 0.9, 0.5]


def test_failures_are_isolated_and_logged(caplog):
    calls = []
    failing, healthy = Subscriber(), Subscriber()

    @failing.subscribe("accuracy")
    def fail(value):
        raise StopIteration

    @failing.subscribe("accuracy")
    async def fail_async(value):
        raise ValueError("queue offline")

    healthy.register("accuracy", calls.append)
    with Publisher() as publisher:
        publisher.register(failing, healthy)
        publisher.publish(1, "accuracy")
        publisher.publish(2, "accuracy")
    assert sorted(calls) == [1, 2]
    assert "accuracy" in caplog.text
    assert "StopIteration" in caplog.text
    assert "queue offline" in caplog.text


def test_async_dependencies_live_through_await_and_rollback(caplog):
    state = []
    subscriber = Subscriber()

    def connection():
        state.append("open")
        try:
            yield "db"
        finally:
            state.append("close")

    async def session(db=Depends(connection)):
        try:
            yield db
        except ValueError:
            state.append("rollback")
            raise
        else:
            state.append("commit")
        finally:
            state.append("release")

    async def credentials():
        return 42

    @subscriber.subscribe("write")
    async def write(message, db=Depends(session), key=Depends(credentials)):
        await asyncio.sleep(0)
        state.append((message, db, key))
        if message == "fail":
            raise ValueError("write failed")

    async def run():
        await write("direct")
        async with Publisher() as publisher:
            publisher.register(subscriber)
            publisher.publish("fail", "write")
            await publisher.drain()
            publisher.publish("ok", "write")

    asyncio.run(run())
    assert state == [
        "open",
        ("direct", "db", 42),
        "commit",
        "release",
        "close",
        "open",
        ("fail", "db", 42),
        "rollback",
        "release",
        "close",
        "open",
        ("ok", "db", 42),
        "commit",
        "release",
        "close",
    ]
    assert "write failed" in caplog.text


def test_invalid_registrations_are_rejected():
    subscriber = Subscriber()
    with pytest.raises(ValueError):
        subscriber.subscribe()
    with pytest.raises(ValueError):
        subscriber.subscribe("valid", " ")
    with pytest.raises(TypeError):
        subscriber.subscribe(42)
    with pytest.raises(TypeError):
        subscriber.register("topic", lambda: None)
    with pytest.raises(ValueError):
        Publisher(max_pending=0)
    with pytest.raises(TypeError):

        @subscriber.subscribe("topic")
        def bad(message):
            yield message


def test_sqlite_and_async_queue(tmp_path):
    import sqlite3
    from contextlib import closing

    path = tmp_path / "metrics.sqlite"
    subscriber = Subscriber()

    def database():
        # One transaction inside the same worker thread as the synchronous handler.
        with closing(sqlite3.connect(path)) as db, db:
            yield db

    @subscriber.subscribe("loss")
    def persist(value, db=Depends(database)):
        db.execute("CREATE TABLE IF NOT EXISTS losses (value REAL)")
        db.execute("INSERT INTO losses VALUES (?)", (value,))

    async def run():
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        @subscriber.subscribe("loss")
        async def send(value):
            assert asyncio.get_running_loop() is loop
            await queue.put(value)

        async with Publisher() as publisher:
            publisher.register(subscriber)
            await asyncio.to_thread(publisher.publish, 0.5, "loss")
            publisher.publish(0.25, "loss")
        assert sorted([queue.get_nowait(), queue.get_nowait()]) == [0.25, 0.5]

    asyncio.run(run())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT value FROM losses ORDER BY value").fetchall() == [(0.25,), (0.5,)]


def test_snapshot_context_and_closed_subscriber():
    from contextvars import ContextVar

    run_id = ContextVar("run_id")
    calls = []
    subscriber = Subscriber()

    @subscriber.subscribe("loss")
    async def store(value):
        calls.append((run_id.get(), value))

    async def run():
        async with Publisher() as publisher:
            publisher.register(subscriber)
            for value in [1, 2]:
                run_id.set(str(value))
                publisher.publish(value, "loss")
            await subscriber.aclose()
            publisher.publish(3, "loss")
            with pytest.raises(RuntimeError, match="closed"):
                publisher.register(subscriber)
            with pytest.raises(RuntimeError, match="closed"):
                subscriber.register("loss", store)

    asyncio.run(run())
    assert sorted(calls) == [("1", 1), ("2", 2)]


def test_cancelled_subscriber_does_not_cancel_delivery(caplog):
    calls = []
    subscriber = Subscriber()

    @subscriber.subscribe("test")
    async def cancel(message):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    subscriber.register("test", calls.append)
    subscriber.register("test", calls.append)

    with Publisher() as pub:
        pub.register(subscriber)
        pub.publish(1, "test")
        pub.publish(2, "test")
    assert sorted(calls) == [1, 2]
    assert "cancelled" in caplog.text


def test_slow_database_does_not_delay_later_messages_to_queue():
    async def run():
        database = Subscriber(max_concurrency=1)
        queue = Subscriber()
        started = Event()
        release = Event()
        later = asyncio.Event()
        writes = []

        @database.subscribe("metrics")
        def slow(value):
            started.set()
            assert release.wait(5)
            writes.append(value)

        @queue.subscribe("metrics")
        async def fast(value):
            if value == 2:
                later.set()

        async with Publisher() as publisher:
            publisher.register(database, queue)
            publisher.publish(1, "metrics")
            try:
                assert await asyncio.to_thread(started.wait, 2)
                publisher.publish(2, "metrics")
                await asyncio.wait_for(later.wait(), 2)
                assert not writes
            finally:
                release.set()
        assert sorted(writes) == [1, 2]

    asyncio.run(run())


def test_same_handler_overlaps_and_releases_capacity_out_of_order():
    async def run():
        sub = Subscriber(max_concurrency=2)
        release = asyncio.Event()
        first = asyncio.Event()
        second = asyncio.Event()
        third = asyncio.Event()
        done = []

        @sub.subscribe("run")
        async def send(value):
            if value == 1:
                first.set()
                await release.wait()
            else:
                (second if value == 2 else third).set()
            done.append(value)

        async with Publisher(max_pending=2) as publisher:
            publisher.register(sub)
            publisher.publish(1, "run")
            try:
                await asyncio.wait_for(first.wait(), 2)
                publisher.publish(2, "run")
                await asyncio.wait_for(second.wait(), 2)
                # The callback retires message 2 independently of message 1.
                async with asyncio.timeout(2):
                    while True:
                        try:
                            publisher.publish(3, "run")
                            break
                        except asyncio.QueueFull:
                            await asyncio.sleep(0)
                await asyncio.wait_for(third.wait(), 2)
                assert done == [2, 3]
            finally:
                release.set()
        assert done == [2, 3, 1]

    with pytest.raises(ValueError, match="max_concurrency"):
        Subscriber(max_concurrency=0)
    asyncio.run(run())


def test_annotated_subscriber_and_concurrent_dependency_resources():
    from typing import Annotated

    async def run():
        sub = Subscriber()
        active = set()
        all_started = asyncio.Event()
        seen = []

        async def resource():
            key = object()
            active.add(key)
            if len(active) == 2:
                all_started.set()
            try:
                yield key
            finally:
                active.remove(key)

        @sub.subscribe("metric")
        async def save(value, key: Annotated[object, Depends(resource)]):
            await asyncio.wait_for(all_started.wait(), 2)
            assert key in active
            seen.append(key)

        async with Publisher() as publisher:
            publisher.register(sub)
            publisher.publish(1, "metric")
            publisher.publish(2, "metric")
        assert len(set(seen)) == 2
        assert not active

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("wrapper_first", [False, True])
def test_reconnect_injected_handler_once(asynchronous, wrapper_first):
    first, second = Subscriber(), Subscriber()
    calls = []

    def source():
        raise AssertionError("expected a subscriber override")

    first.override(source, lambda: "first")
    second.override(source, lambda: "second")

    def record(value, origin=Depends(source)):
        calls.append((origin, value))

    async def record_async(value, origin=Depends(source)):
        await asyncio.sleep(0)
        calls.append((origin, value))

    original = record_async if asynchronous else record
    old = first.register("loss", original)
    first.unsubscribe("loss")
    a, b = (old, original) if wrapper_first else (original, old)
    rebound = first.register("loss", a)
    assert first.register("loss", b) is rebound

    with Publisher() as publisher:
        publisher.register(first, second)
        publisher.publish(1, "loss")
        first.unsubscribe("loss", old)
        second.register("loss", old)
        second.register("loss", original)
        publisher.publish(2, "loss")
        second.unsubscribe("loss", original)
        publisher.publish(3, "loss")

    assert sorted(calls) == [("first", 1), ("second", 2)]
