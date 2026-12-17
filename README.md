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

Usually, a machine learning model consists of more than just a neural network. In practice, it involves a cluster of interrelated objects that need to work together to perform a specific task. For example, in a classification problem, you may need:

- The neural network itself

- A loss function to guide training

- An optimizer to update parameters

- Metrics to evaluate performance

- Additional logic for training, evaluation, or preprocessing

All these components form a cohesive unit that must be managed consistently. To reflect this in our code and ensure proper encapsulation, we can define an `Aggregate`.

```python 
from torch import Tensor 
from torch.nn import Module
from torch.optim import Optimizer
from torchsystem import Aggregate
from torchsystem.registry import gethash, getname

class Classifier(Aggregate):
    def __init__(self, nn: Module, criterion: Module, optimizer: Optimizer):
        super().__init__()
        self.epoch = 0
        self.nn = nn
        self.criterion = criterion
        self.optimizer = optimizer
        self.name = getname(nn)
        self.hash = gethash(nn)

    def forward(self, input: Tensor) -> Tensor:
        return self.nn(input)
     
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

This aggregate wraps all the essential components of a classification model and exposes clear methods (fit and evaluate) for performing domain-specific tasks. 

By using an aggregate:

- State changes are managed consistently.

- Training and evaluation logic is encapsulated within the model itself.

- Additional components, such as metrics or logging, can be easily integrated.

This approach ensures that your model is more than just a network—it’s a self-contained, manageable unit ready to interact with services and pipelines.

Note: We imported two utility functions from the registry module: `gethash` and `getname`.

- `gethash(nn)` fingerprints the registered class and its constructor configuration. Networks with the same configuration share a fingerprint even when their trained weights differ.

- `getname(nn)` provides a human-readable, non-unique name for the network.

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
):
    model.phase = "train"
    loss = average_loss(model.fit, loader, device)
    producer.dispatch(Trained(model, {"loss": loss}))


@service.handler
def evaluate(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
):
    model.phase = "evaluation"
    with inference_mode():
        loss = average_loss(model.evaluate, loader, device)
    producer.dispatch(Evaluated(model, {"loss": loss}))
```

### Consumers

Register a consumer with `training.producer.register(checkpoints.consumer)`. Dispatch matches the exact event class, so unrelated events can share a name. A union subscribes to each type. Generic annotations such as `list[int]` match their runtime class, `list`.

[ProdCon](docs/prodcon.md) runs synchronous handlers once per registration in order and propagates the first exception. Registering the same consumer or handler again has no effect. Changes made during a dispatch apply to subsequent dispatches. Use `consumer.unregister(EventType, handler)` or `producer.unregister(consumer)` to disconnect.

The MNIST consumer increments the epoch, reports the loss and saves a checkpoint. The `examples.checkpoint` helper lives in this repository.

```python
from dataclasses import dataclass

from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from torchsystem.services import Consumer, Publisher

consumer = Consumer(provider=provider)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def print_metrics(event: Trained | Evaluated):
    print("-----------------------------------------------------------------")
    print(f"{event.model.phase} epoch {event.model.epoch}, Average loss: {event.results['loss'].item()}, ")
    print("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained):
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

Move the network to its target device before creating the optimizer. The example pipeline builds the classifier, prepares a run according to the command line, and optionally compiles the classifier on GPU.

```python
from src.classifier import Classifier
from src.training import device, provider
from torch.nn import Module
from torch.optim import Optimizer

from examples.checkpoint import prepare
from torchsystem import Depends
from torchsystem.compiler import Compiler, compile

compiler = Compiler[Classifier](provider=provider)


@compiler.step
def build_model(nn: Module, criterion: Module, optimizer: Optimizer, args):
    classifier = Classifier(nn, criterion, optimizer)
    prepare(classifier, args, "synthetic-MNIST" if args.smoke else "MNIST")
    return classifier


@compiler.step
def compile_model(classifier: Classifier, device: str = Depends(device)):
    return compile(classifier) if device != "cpu" else classifier
```

### Training script

From a checkout with PyTorch installed, run a complete CPU epoch using synthetic data without downloading datasets.

```bash
python examples/mnist-mlp/main.py --smoke
python examples/cifar-vit/main.py --smoke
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

Use `torchsystem.services.event`, `Producer` and `Consumer` for synchronous dispatch. The separate `torchsystem.domain.Event` and `Events` queue API has been removed. Replace queue commits with explicit dispatch where side effects should occur.

Configuration hashes now start with `v2-`. Use `gethash(model, version=1)` with the original constructor arguments and keyword order to find legacy filenames. Registration no longer changes PyTorch serialization permissions.

## Features

Here is a more detailed list of features with links to their documentation.

- [**Aggregates**](https://eric-m-cardozo.github.io/TorchSystem/domain/): Define the structure of your domain by grouping related entities and enforcing consistency within their boundaries. They encapsulate both data and behavior, ensuring that all modifications occur through controlled operations.

- [**Registry**](https://eric-m-cardozo.github.io/TorchSystem/registry/) — Capture constructor metadata and compare model configurations.

- [**Dependency Injection**](https://eric-m-cardozo.github.io/TorchSystem/depends/): The framework provides a robust dependency injection system that allows you to define and inject dependencies. This enables you to define your logic in terms of interfaces and inject implementations later. 

- [**Compilers**](https://eric-m-cardozo.github.io/TorchSystem/compiler/): Building aggregates can be a complex process. In the context of deep learning, aggregates not only need to be built but also compiled, making compilation an integral part of the construction process. This framework provides a Compiler class to help define and manage the compilation process for your aggregates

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
