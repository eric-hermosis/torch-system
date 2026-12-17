# TorchSystem.

This framework will help you to create powerful and scalable systems using the PyTorch library. It is designed under the principles of domain driven design (DDD) and includes built-in message patterns and a robust dependency injection system. It enables the creation of stateless, modular service layers and robust domain models. This design facilitates better separation of concerns, testability, and scalability, making it ideal for complex IA training systems. You can find the full documentation here: [eric-m-cardozo.github.io/TorchSystem/](https://eric-m-cardozo.github.io/TorchSystem/)

## Disclaimer:

TorchSystem is an independent, open-source project and is not affiliated with, endorsed by, or sponsored by Meta or PyTorch. The name is for descriptive purposes only and does not imply any official connection.

## Table of contents:

- [Introduction](#introduction)
- [Installation](#installation)
- [Getting Started](#getting-started) 
- [Features](#features)
- [License](#license)

## Introduction

In domain driven design, an aggregate is a cluster of associated objects that we treat as a unit for the purpose of data changes. It acts as a boundary around its constituent objects, encapsulating their behavior and ensuring that all changes to its state occur through well-defined entry points.

In the context of deep learning, a model not only consists of a neural network but also a set of associated objects that are necessary for the tasks it performs, such as loss functions, tokenizers, classification heads etc. This cluster of objects defines an aggregate.

While aggregates are in charge of data, in order to perform actions, we need to define services. Services are stateless operations that fulfill domain-specific tasks. For example, when training a neural network, the model doesn't own the data on which it is trained or how the training is performed. The training process is a stateless operation that resides outside the model and should be defined as a service.

Services may produce data, such as events, metrics, or logs, that are not their responsibility to handle. This introduces the need for a messaging system that allows services to communicate with each other.

With all this in mind, the need for a well-defined framework that defines aggregates and handles service interactions becomes evident. While it is up to the developer to define his domain, this framework provides a set of tools to facilitate their implementation.

## Installation

TorchSystem requires Python 3.12 or later and PyTorch. [Install PyTorch](https://pytorch.org/get-started/locally/) for your hardware first. TorchSystem leaves that choice to you.

```bash
python -m pip install torchsystem
```

### Local development

From the repository root, use Poetry 2.3.2 to reproduce the CI checks. If you need a specific PyTorch build, use its installation command with `poetry run` in the third step.

```bash
poetry check --lock --strict
poetry install --only tests
poetry run python -m pip install torch
poetry run ruff check
poetry run ruff format --check
poetry run mypy torchsystem
poetry run coverage run -m pytest
poetry run coverage report
poetry build
```

## Getting Started

### Aggregates

An [Aggregate](docs/domain.md) keeps the classifier's training methods available while its network runs on one device or across workers. Pass the trainable network to the base constructor. Calling `self(inputs)` uses the active parallel wrapper.

```python
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

from torchsystem import Aggregate
from torchsystem.registry import gethash, getname


class Classifier(Aggregate):
    def __init__(self, network: Module, criterion: Module, optimizer: Optimizer) -> None:
        super().__init__(network)
        self.epoch = 0
        self.criterion = criterion
        self.optimizer = optimizer
        self.name = getname(network)
        self.hash = gethash(network)

    def loss(self, outputs: Tensor, targets: Tensor) -> Tensor:
        return self.criterion(outputs, targets)

    def fit(self, inputs: Tensor, targets: Tensor) -> Tensor:
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.loss(outputs, targets)
        loss.backward()
        self.optimizer.step()
        return loss

    def evaluate(self, inputs: Tensor, targets: Tensor) -> Tensor:
        outputs = self(inputs)
        return self.loss(outputs, targets)
```

Use `model.unwrapped` for portable network checkpoints. The example keeps the epoch on the classifier. The registry supplies a configuration fingerprint through `gethash(network)` and a display name through `getname(network)`.

To use functions from the registry module, you first need to register your neural network with the framework. For example:

```python 
from model import MLP
from torchsystem import registry

registry.register(MLP)
```
For more details and advanced usage, see the full documentation.

### Services

The MNIST training service calculates loss per sample across the entire loader. It emits a typed event after each phase. The application supplies the device through a provider.

```python
from typing import Iterable

from src.classifier import Classifier
from torch import Tensor, inference_mode

from examples.cli import average_training_metrics
from torchsystem.depends import Depends, Provider
from torchsystem.services import Producer, Service, event

provider = Provider()
producer = Producer()
service = Service(provider=provider)


def device() -> str: ...


@event
class Trained:
    model: Classifier
    results: dict[str, Tensor]


@event
class Evaluated:
    model: Classifier
    results: dict[str, Tensor]


def average_loss(step, loader, device):
    total = 0
    count = 0
    for inputs, targets in loader:
        loss = step(inputs.to(device), targets.to(device))
        total = total + loss.detach() * len(targets)
        count += len(targets)
    if not count:
        raise ValueError("Cannot compute loss from an empty loader")
    return total / count


@service.handler
def train(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.train()
    loss = average_loss(model.fit, loader, device)
    producer.dispatch(Trained(model, average_training_metrics({"loss": loss})))


@service.handler
def evaluate(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.eval()
    with inference_mode():
        loss = average_loss(model.evaluate, loader, device)
    producer.dispatch(Evaluated(model, {"loss": loss}))
```

### Consumers

Register a consumer with `training.producer.register(checkpoints.consumer)`. Dispatch matches the exact event class, so unrelated events can share a name. A union subscribes to each type. Generic annotations such as `list[int]` match their runtime class, `list`.

[ProdCon](docs/prodcon.md) runs synchronous handlers once per registration in order and propagates the first exception. Registering the same consumer or handler again has no effect. Changes made during a dispatch apply to subsequent dispatches. Use `consumer.unregister(EventType, handler)` or `producer.unregister(consumer)` to disconnect.

The MNIST consumer increments the epoch, reports the loss and saves a checkpoint. The `examples.checkpoint` helper lives in this repository.

```python
from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from examples.cli import is_primary
from torchsystem.services import Consumer

consumer = Consumer(provider=provider)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def print_metrics(event: Trained | Evaluated) -> None:
    if not is_primary():
        return
    phase = "train" if event.model.training else "evaluation"
    print("-----------------------------------------------------------------")
    print(f"{phase} epoch {event.model.epoch}, Average loss: {event.results['loss'].item()}, ")
    print("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained) -> None:
    if not is_primary():
        return
    save(event.model)
```

### Pub/Sub

Keep training decisions in synchronous producer/consumer handlers. Use string topics to send metrics to external tools without waiting for I/O. A subscriber can mix synchronous and asynchronous handlers.

```python
import asyncio
from torchsystem.services import Publisher, Subscriber

async def main():
    subscriber = Subscriber()
    queue = asyncio.Queue()

    @subscriber.subscribe("training.loss")
    def log(loss: float):
        print(loss)

    @subscriber.subscribe("training.loss")
    async def enqueue(loss: float):
        await queue.put(loss)

    async with Publisher() as publisher:
        publisher.register(subscriber)
        publisher.publish(0.42, "training.loss")

asyncio.run(main())
```

In a synchronous training script, use `with Publisher() as publisher:` instead. Both contexts drain accepted messages on exit. You can also use `flush()` in a script or `await drain()` in an async application.

Publishing queues work and returns `None`. Messages can finish out of order. Each subscriber allows up to four concurrent handler calls per publisher by default. Set `Subscriber(max_concurrency=1)` for a client that cannot handle overlapping calls. Failures are logged independently. A full queue raises `asyncio.QueueFull` at the configured limit of `max_pending` messages (default 1024). See the [Pub/Sub guide](docs/pubsub.md) for SQLite, dependency lifetimes, shutdown and unsubscription.

### Compiler

A [Compiler](docs/compiler.md) runs your steps in order. Pass a `Context` to add automatic device placement, graph compilation and parallel execution. In the MNIST example the first step places parameters before creating the optimizer. The second restores the checkpoint before the compiler wraps the network.

```python
from argparse import Namespace

from src.classifier import Classifier
from src.training import provider
from torch.nn import CrossEntropyLoss, Module
from torch.optim import SGD

from examples.checkpoint import prepare
from torchsystem import Compiler, Context, Depends
from torchsystem.compiler import current_context

compiler = Compiler[Classifier](provider=provider)


@compiler.step
def build_model(
    network: Module, arguments: Namespace, context: Context = Depends(current_context)
) -> tuple[Classifier, Namespace]:
    # Moving the network can replace parameters. Build the optimizer afterwards.
    network.to(context.device)
    optimizer = SGD(network.parameters(), lr=arguments.lr)
    return Classifier(network, CrossEntropyLoss(), optimizer), arguments


@compiler.step
def restore(classifier: Classifier, arguments: Namespace) -> Classifier:
    prepare(classifier, arguments, "synthetic-MNIST" if arguments.smoke else "MNIST")
    return classifier
```

Use `compiler.compile(network, arguments, context=Context("cpu", backend=None))` for eager CPU execution. For a single process with two GPUs use `Context(devices=["cuda:0", "cuda:1"])`. For one process per GPU use `Context("cuda", distributed=True)` with an initialized process group. The default graph backend is Inductor.

### Training script

From a checkout with PyTorch installed, run a complete CPU epoch using synthetic data without downloading datasets.

```bash
python examples/mnist-mlp/main.py --smoke
python examples/cifar-vit/main.py --smoke
```

Run the same pipeline with two distributed CPU workers. The scripts initialize Gloo, shard training data, and save a single checkpoint on rank zero.

```bash
torchrun --standalone --nproc-per-node=2 examples/mnist-mlp/main.py --smoke
torchrun --standalone --nproc-per-node=2 examples/cifar-vit/main.py --smoke
```

For real MNIST and CIFAR-10 data, install a compatible torchvision build with `python -m pip install -r examples/requirements.txt` and omit `--smoke`. CIFAR-10 trains depths 3, 6 and 9 by default. Use `--layers 3` to select one depth.

Each fresh run prints a new checkpoint path under `data/weights`. Replace `PATH` below with the path printed by the MNIST smoke run.

```bash
python examples/mnist-mlp/main.py --smoke --resume PATH
python examples/mnist-mlp/main.py --smoke --weights PATH --lr 0.1
```

- `--resume` validates the architecture, dataset, batch size and optimizer settings. It restores the network, optimizer and epoch and replaces the checkpoint atomically after training. Use the same `--layers` for CIFAR-10.
- `--weights` loads compatible network weights into a new run at epoch zero. This also works with older example files that have an `nn` entry and matching tensor shapes.
- `--epochs` specifies additional epochs. Smoke mode always runs one. These examples do not restore RNG or data loader state, so resumed runs can follow a different sample order.

### Migration notes

Pass the network to `Aggregate(network)`. Use `train()`, `eval()` and `training` for mode changes. Keep identity and epoch tracking in application code. See the [Aggregate migration guide](docs/domain.md) for checkpoint handling and removed hooks.

Use `torchsystem.services.event`, `Producer` and `Consumer` for synchronous dispatch. The separate `torchsystem.domain.Event` and `Events` queue API has been removed. Replace queue commits with explicit dispatch where side effects should occur.

Configuration hashes now start with `v2-`. Use `gethash(model, version=1)` with the original constructor arguments and keyword order to find legacy filenames. Registration no longer changes PyTorch serialization permissions.

## Features

Here is a more detailed list of features with links to their documentation.

- [**Aggregates**](docs/domain.md) keep training methods local while the network runs across devices.

- [**Registry**](https://eric-m-cardozo.github.io/TorchSystem/registry/) — Capture constructor metadata and compare model configurations.

- [**Dependency Injection**](https://eric-m-cardozo.github.io/TorchSystem/depends/): The framework provides a robust dependency injection system that allows you to define and inject dependencies. This enables you to define your logic in terms of interfaces and inject implementations later. 

- [**Compilers**](docs/compiler.md) build models through user-defined steps and prepare them for an execution context.

- [**Services**](https://eric-m-cardozo.github.io/TorchSystem/services/): Define stateless operations that fulfill domain-specific tasks using ubiquitous language. 

- [**Producers/Consumers**](https://eric-m-cardozo.github.io/TorchSystem/prodcon/): Events produced by services can be delivered by producers to several consumers. This allows you to decouple services and define complex interactions between them. 

- [**Publisher/Subscriber**](https://eric-m-cardozo.github.io/TorchSystem/pubsub/): Data also can be delivered with the publisher/subscriber pattern. Publishers can send data to subscribers using a topic-based system.

## License

This project is licensed under the Apache License 2.0. You can view a copy of the license at the following link:

[Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0)

### Summary of the Apache License 2.0

The Apache License 2.0 allows for the use, modification, and distribution of the software under the conditions specified in the full license. Some key conditions include:

- You must include a copy of the copyright notice and the license in any distribution of the software.
- You may not use the project's names or trademarks without explicit permission.
- The software is provided "as is", without warranties of any kind.

For full details, please review the complete license text [here](http://www.apache.org/licenses/LICENSE-2.0).
