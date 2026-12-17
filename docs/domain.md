# Aggregate

An `Aggregate` is a PyTorch module that keeps training methods, loss functions, and
optimizer state together while its network can run across devices. Pass the trainable
network to `super().__init__(network)`. Keep all trainable parameters in this network
so distributed training synchronizes every gradient.

```python
from torch import Tensor
from torch.nn import Linear
from torchsystem import Aggregate, Compiler, Context


class Regressor(Aggregate):
    def loss(self, inputs: Tensor, targets: Tensor) -> Tensor:
        return (self(inputs) - targets).square().mean()


model = Compiler[Regressor](Context("cpu", backend=None)).compile(Regressor(Linear(4, 1)))
model.train()
```

The default forward method calls `self.network`. If you override forward, call
`self.network(...)` to keep parallel execution active. Your methods remain available on the
aggregate after [compilation](compiler.md). Use `model.context` for the selected target.

For gradient accumulation, put both forward and backward inside `with model.no_sync():`
for intermediate batches. Run the final batch outside the block to synchronize accumulated
gradients before the optimizer step. The block has no effect outside DistributedDataParallel.

## Migrating from 1.5

- Pass the network to the base constructor and replace calls to `self.nn(...)` with
  `self(...)` or `self.network(...)`.
- Replace phase assignments with `model.train()` and `model.eval()`. Read `model.training`
  for the current mode. Use `torch.inference_mode()` separately for evaluation.
- Keep identifiers and progress on your subclass or in application state. The base
  `id`, `initialize`, `is_initialized`, `phase`, `onphase`, and `onepoch` APIs were removed.
  Use explicit service logic or a synchronous ProdCon handler to update the epoch.
- Save `model.unwrapped.state_dict()` to keep network keys portable between single and
  distributed runs. Load those weights with `model.unwrapped.load_state_dict(weights)`.
  The examples retain the existing `nn` checkpoint entry. If you saved an entire legacy
  aggregate, extract its network state using the original attribute prefix first.

::: torchsystem.domain.aggregate
    options:
      show_source: false
