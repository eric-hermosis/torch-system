# Compiler and execution context

`Compiler` runs your build steps in registration order. A `Context` adds a final stage that
moves the model, sets up graph compilation, and selects parallel execution. Pass a default
to the compiler or override it for a single call with `compile(..., context=target)`.

## Build and restore a model

```python
from pathlib import Path

import torch
from torch.nn import Linear
from torchsystem import Aggregate, Compiler, Context, Depends
from torchsystem.compiler import current_context

compiler = Compiler[Aggregate](Context("cpu", backend="eager"))


@compiler.step
def build(
    features: int, checkpoint: Path | None = None, context: Context = Depends(current_context)
) -> tuple[Aggregate, Path | None]:
    network = Linear(features, 1).to(context.device)
    model = Aggregate(network)
    model.optimizer = torch.optim.Adam(network.parameters())
    return model, checkpoint


@compiler.step
def restore(model: Aggregate, checkpoint: Path | None) -> Aggregate:
    if checkpoint is not None:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.unwrapped.load_state_dict(weights)
    return model


model = compiler.compile(16)
prediction = model(torch.ones(2, 16))
```

The first step receives your arguments. Each later step receives the previous result.
Tuples expand into positional arguments. A single value, including `None`, passes through
as one argument. `Depends(current_context)` also works in nested providers and uses the
target for the current call.

Move the network before constructing an optimizer because device changes can replace
parameters. Aggregates check the parameter devices of optimizers attached directly as
attributes before moving. Restore weights and optimizer state in your steps. Let the compiler own
parallel wrapping and graph compilation. Avoid a second manual `torch.compile` step.

## Choose a target

| Context | Execution |
| --- | --- |
| `Context("cpu")` | Single CPU process with Inductor |
| `Context("cuda:0")` | One CUDA device |
| `Context(devices=["cuda:0", "cuda:1"])` | One process with PyTorch DataParallel, inputs and outputs on the first device |
| `Context("cpu", distributed=True)` | DistributedDataParallel with one CPU worker per process |
| `Context("cuda", distributed=True)` | DistributedDataParallel using the CUDA index from LOCAL_RANK |

The default graph backend is `"inductor"`. Compilation is lazy and the first forward pass
can take longer. Use `backend="eager"` to exercise graph capture with eager execution, or
`backend=None` to skip graph capture while retaining placement and parallelism.
This setting is independent of the process group backend such as Gloo or NCCL.

With no registered steps, pass one model directly. A plain PyTorch module returns the
execution module itself, including its parallel wrapper when applicable. An
[Aggregate](domain.md) retains its type and exposes the execution module as `network`.

```python
from torch.nn import Linear, Module
from torchsystem import Compiler, Context

model = Compiler[Module]().compile(Linear(16, 1), context=Context("cpu", backend=None))
```

Omit the context to run only your custom steps. This supports existing pipelines that
manage their own compilation. Use a fresh model when switching execution targets.

When migrating a pipeline, reserve the keyword `context` for the execution target. If an
intermediate step previously returned `None` to replay the original inputs, return those
inputs explicitly. A compiler without steps now requires one positional model argument.

## Launch distributed training

Launch one process per device. The application initializes the default process group
before compilation and destroys it after training. For CUDA, select the local device
before initializing NCCL. You can pass an explicit device such as `"cuda:1"` instead of
relying on `LOCAL_RANK`. Each process must participate in the same training collectives.

Both example scripts handle the process group lifecycle. Run either from the checkout.

```bash
torchrun --standalone --nproc-per-node=2 examples/mnist-mlp/main.py --smoke
torchrun --standalone --nproc-per-node=2 examples/cifar-vit/main.py --smoke
```

Smoke runs use synthetic CPU data and Gloo. Without `--smoke`, the scripts use CUDA and
NCCL when available. Provide one visible GPU per process in that case. Each training
worker uses a DistributedSampler and sets its epoch before each pass. The sampler may
repeat samples to give all workers equal batch counts. The configured batch size is per
worker. Training metrics are averaged across workers. Each worker evaluates the complete
validation set to avoid padding. Only rank zero writes checkpoints and reports metrics.

::: torchsystem.context.Context
    options:
      show_source: false

::: torchsystem.compiler
    options:
      show_source: false
