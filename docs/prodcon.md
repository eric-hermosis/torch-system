# Synchronous events with Producer and Consumer

Use ProdCon when training must wait for a handler to finish or act on its failure. For example, a checkpoint must finish before the next epoch can change the model. Use [Pub/Sub](pubsub.md) for asynchronous delivery to external tools.

```python
from torchsystem.services import Consumer, Producer, event

@event
class EpochCompleted:
    epoch: int

producer = Producer()
consumer = Consumer()
seen = []

@consumer.handler
def record(message: EpochCompleted):
    seen.append(message.epoch)

producer.register(consumer)
producer.register(consumer)  # Repeating the connection has no effect.
producer.dispatch(EpochCompleted(1))
assert seen == [1]

consumer.unregister(EpochCompleted, record)
producer.unregister(consumer)
```

## Dispatch behavior

- Use a synchronous function with a typed first positional parameter. Coroutine and generator handlers are rejected. A sync handler that returns an awaitable raises `TypeError` before its dependencies finish cleanup.
- Dispatch matches the exact event class. A union registers one handler for each member. Generic aliases match their runtime class, so `list[int] | list[str]` registers once for `list`.
- Each consumer runs once in registration order. Within a consumer, handlers run in registration order. The first exception propagates to the caller and stops the remaining handlers and consumers.
- Dispatch takes a snapshot of all matching handlers before the first call. Adding or removing a route during a handler affects the next dispatch, including a nested dispatch. Direct `consumer.consume(message)` follows the same rules within that consumer.
- `consumer.register(EventType, handler)` accepts an explicit type. Registering the same handler twice for one type on one consumer has no effect. Different instances of the same class can each register their own method.
- `consumer.unregister(EventType, handler)` accepts the original or decorated handler. Omit the handler to remove all handlers for a type or union. `producer.unregister(*consumers)` disconnects consumers. Repeated removal is safe.
- `consumer.types` describes the registered classes by generated name. A unique name maps to a class. When names collide, the value is a tuple of all matching classes. Routing always uses the classes themselves.

::: torchsystem.services.prodcon
    handler: python
    options:
      show_root_heading: false
      show_source: false
