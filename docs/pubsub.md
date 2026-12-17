# Sending messages to external tools

Use `Producer` and `Consumer` for synchronous events inside the training process. Keep decisions such as early stopping there. Use `Publisher` and `Subscriber` for one-way delivery to external tools. You provide handlers for your database driver, logging library or message queue client.

## Synchronous training scripts

```python
import sqlite3
from contextlib import closing
from torchsystem import Depends
from torchsystem.services import Publisher, Subscriber

metrics = Subscriber(max_concurrency=1)

def database():
    with closing(sqlite3.connect("metrics.sqlite")) as db, db:
        yield db

@metrics.subscribe("training.loss")
def persist(loss: float, db=Depends(database)):
    db.execute("CREATE TABLE IF NOT EXISTS losses (value REAL)")
    db.execute("INSERT INTO losses VALUES (?)", (loss,))

with Publisher() as publisher:
    publisher.register(metrics)
    publisher.publish(0.42, "training.loss")
    publisher.publish(0.37, "training.loss")
```

The first matching publication starts a private event loop for a synchronous script. Sync handlers execute in worker threads. Create thread-affine resources inside a handler or a generator dependency as shown above. The context manager waits for accepted work and shuts down the private loop. Call `publisher.flush()` to wait without closing, or `publisher.close()` for explicit shutdown.

## Async applications

A subscriber can mix `def` and `async def` handlers. Use `async with` to bind the publisher to your running event loop, especially when an async connection pool or queue belongs to that loop.

```python
import asyncio
from torchsystem.services import Publisher, Subscriber

async def main():
    queue = asyncio.Queue()
    metrics = Subscriber()

    @metrics.subscribe("training.loss", "validation.loss")
    async def enqueue(loss: float):
        await queue.put(loss)

    @metrics.subscribe("training.loss")
    def log(loss: float):
        print(loss)

    async with Publisher() as publisher:
        publisher.register(metrics)
        publisher.publish(0.42, "training.loss")
        await publisher.drain()
        assert queue.get_nowait() == 0.42

asyncio.run(main())
```

Use your async client's send operation in place of `queue.put`. Async handlers accept sync or async dependencies, including generators that yield a resource once. Their resources stay open across awaits and receive handler exceptions before cleanup. Use sync dependencies for sync handlers. For asynchronous shutdown outside a context manager, call `await publisher.aclose()` before stopping the event loop.

## Independent delivery

Use a separate subscriber for each external tool so a slow write does not occupy another tool's concurrency slots.

```python
database = Subscriber("database", max_concurrency=1)
queue = Subscriber("queue", max_concurrency=8)

# Register your database and queue handlers on the same topic.
publisher = Publisher(max_pending=1024)
publisher.register(database, queue)
```

Suppose the first database write is still running when the second loss arrives. The queue handler can process both values while the second database write waits. A handler can also run concurrently with itself when its subscriber allows multiple calls. Avoid sharing mutable per-message state or a transaction between calls.

The default limit is four active handler calls per subscriber **per publisher**, shared across topics. Set it to match the external client's capacity. A limit of one prevents overlap within that subscriber on one publisher. Sync handlers still share the event loop's thread pool. Use timeouts for external I/O and avoid blocking the event loop in async handlers.

## Delivery contract

- `publish(message, topic)` enqueues work and returns `None`. No subscriber result or external acknowledgement reaches the sender. Handler failures are logged with the topic. Other handlers continue.
- Topics are nonempty strings matched exactly. Unknown topics are ignored. Subscribing the same handler twice to the same topic on one subscriber has no additional effect. You can reconnect or unsubscribe with either the original function or its decorated form. Reconnecting uses the receiving subscriber’s dependency overrides.
- Each publication captures its matching handlers and current context. Routing changes affect future publications. The message itself travels by reference. Send immutable values such as `loss.detach().item()` instead of a model or a computation graph.
- Messages can start and finish out of order. Include a step number or timestamp in each payload if the destination needs to reconstruct the sequence.
- `Publisher(max_pending=1024)` counts waiting and in-flight messages across all topics. Each message releases its slot as soon as all of its own handlers finish. A persistently stalled destination can eventually exhaust this shared limit. When full, `publish` raises `asyncio.QueueFull` immediately. Choose whether to skip optional telemetry or wait for capacity using `flush()` or `await drain()` before retrying.
- `subscriber.unsubscribe(topic, handler)` removes one handler. Omit the handler to remove the whole topic. `publisher.unregister(subscriber)` disconnects a subscriber. Closing an endpoint disconnects its routes. Already queued deliveries retain their snapshots.
- Direct `subscriber.receive(message, topic)` uses the subscriber's own queue. Inside a handler, forwarded messages join the current sender's queue. Drain from outside handlers.
- The queue lives in memory. Closing drains handler attempts. Durability, retries and delivery guarantees depend on the external system and your handler.

::: torchsystem.services.pubsub
    handler: python
    options:
      show_root_heading: false
      show_source: false
