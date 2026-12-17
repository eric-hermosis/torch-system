### Inject Dependencies in your services.

Dependency Injection (DI) is a design pattern in programming that allows components or functions to declare their dependencies rather than creating them internally. This makes the code more modular, testable, and maintainable.

This framework provides a simple but powerful dependency injection system inspired by the used in the FastAPI library. It works with function-based dependency resolution and handles both standard and generator-based dependencies. It also supports overriding dependencies, allowing you to define your logic using interfaces and override them with concrete implementations later in the code.

Example:

```python
# src/services/training.py
from torch import cuda
from torchsystem import Depends
from torchsystem.services import Service
from sqlalchemy.orm import Session

service = Service() # You will know more about services in the next sections.
                    # For now, just think of it as a decorator that allows you
                    # to inject dependencies in your functions.

def device() -> str:
    return 'cuda' if cuda.is_available() else 'cpu'

def trainer(): 
    raise NotImplementedError('Trainer not implemented')

def db_session() -> Session:
    ...

@service.handler
def train(model, trainer=Depends(trainer), device=Depends(device), db=Depends(db_session)):
    ...
```

In the example above, the `train` function has three dependencies: `trainer`, `device`, and `db`. The `Depends` class is used to declare these dependencies. When the `train` function is called, the dependencies are resolved and passed to the function automatically. As you may have noticed, the last two dependencies are not implemented, they are dependencies that can be overrided when plugging the infrastructure in the application layer.

```python	
# src/app.py
from src.services import training

def trainer():
    return MaybeLightningTrainer()# Maybe you want to use PyTorch Lightning, all it's up to you.

def db_session():
    session = sessionmaker()
    session.begin()
    try:
        yield session
    finally:
        session.close() # Clean up resources

training.service.dependency_overrides[training.trainer] = trainer
training.service.dependency_overrides[training.db_session] = db_session
```

In the example above, we override the `trainer` and `db_session` dependencies with concrete implementations. Note that the `db_session` dependency is a generator-based dependency, which allows you to clean up resources after the dependency is used. There are a lot of situations where you need to clean up resources after using a dependency, for example when working with distributed training, databases, filesystems, tensorboard, etc.

You will see more examples of dependency injection in the next sections, dependency injection is a core concept in this framework and is used extensively in the compiler, services, consumers or subscribers.

Generator dependencies must yield exactly once. They receive exceptions raised by the service or a later dependency. Put cleanup in a `finally` block, rollback in `except` followed by `raise`, and commit in `else`.

### Choosing the dependency model

`inject(provider)` selects a synchronous or asynchronous wrapper from the decorated function. Each call owns a separate dependency scope, including concurrent calls to the same subscriber. Overrides are resolved at call time. Arguments supplied by the caller take precedence over injection.

| Handler | Supported dependencies |
| --- | --- |
| Synchronous | Sync functions and sync generators |
| Asynchronous | Sync functions, coroutines, sync generators and async generators |

Use either a default argument or `Annotated` metadata to declare dependencies. This example keeps an async resource open until the subscriber finishes.

```python
import asyncio
from typing import Annotated

from torchsystem import Depends
from torchsystem.services import Publisher, Subscriber

subscriber = Subscriber()

async def main():
    queue = asyncio.Queue()

    async def destination():
        yield queue

    @subscriber.subscribe("loss")
    async def write(loss: float, target: Annotated[asyncio.Queue, Depends(destination)]):
        await target.put(loss)

    async with Publisher() as publisher:
        publisher.register(subscriber)
        publisher.publish(0.42, "loss")

    assert queue.get_nowait() == 0.42

asyncio.run(main())
```

- If a sync handler needs an async dependency, change the handler to `async def`. Sync resolution raises `TypeError` for an async provider. It never creates an event loop.
- Async handlers run on the delivery loop. Blocking sync factories run in worker threads. For a sync generator used by an async handler, setup and teardown run on the same dedicated worker thread. The handler itself runs on the event loop, so keep thread-affine resources such as SQLite connections inside a fully synchronous handler and its sync dependencies.
- A generator provider may depend on other providers. Resources stay open through handler completion and unwind in reverse order, including when a later dependency fails. Dependency cycles raise `ValueError`.
