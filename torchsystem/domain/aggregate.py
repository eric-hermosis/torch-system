# Copyright 2025 Eric Hermosis.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
#
# For inquiries, visit the documentation at eric-m-cardozo.github.io/TorchSystem/


from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
from torch.nn import DataParallel, Module
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer

from torchsystem.context import Context


class Aggregate(Module):
    """Keep training methods local while the network runs on the selected devices.

    Put all trainable parameters in the network. Call the aggregate or its network for
    forward passes. Access the unwrapped network for portable checkpoints.
    """

    def __init__(self, network: Module) -> None:
        super().__init__()
        if not isinstance(network, Module):
            raise TypeError("The network must be a torch.nn.Module")
        self.network = network
        self.context: Context | None = None

    @property
    def unwrapped(self) -> Module:
        """Return the original network without parallel wrapper state or key prefixes."""
        if isinstance(self.network, (DataParallel, DistributedDataParallel)):
            return self.network.module
        return self.network

    def prepare(self, context: Context) -> None:
        """Place all components and parallelize the network once per aggregate."""
        if self.context is not None:
            if self.context != context:
                raise ValueError("Build a fresh aggregate to change execution context")
            return
        context.validate()
        if context.distributed or len(context.devices) > 1:
            parameters = set(self.network.parameters())
            if any(
                parameter.requires_grad and parameter not in parameters
                for parameter in self.parameters()
            ):
                raise ValueError("All trainable parameters must belong to the parallel network")
        self._validate_optimizers(context.device)
        self.to(context.device)
        self.network = context.wrap(self.network)
        self.context = context

    def _validate_optimizers(self, target: torch.device) -> None:
        """Moving a network can leave its optimizer pointing at obsolete parameters."""
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        for component in vars(self).values():
            if not isinstance(component, Optimizer):
                continue
            devices = {
                parameter.device
                for group in component.param_groups
                for parameter in group["params"]
            }
            for device in devices:
                if device.type != target.type or (
                    device.index is not None and target.index is not None and device != target
                ):
                    raise ValueError(
                        "Move the network to context.device before creating the optimizer"
                    )

    def no_sync(self) -> AbstractContextManager:
        """Accumulate gradients locally. Include both forward and backward in the block."""
        if isinstance(self.network, DistributedDataParallel):
            return self.network.no_sync()
        return nullcontext()

    def forward(self, *arguments: Any, **keywords: Any) -> Any:
        return self.network(*arguments, **keywords)
