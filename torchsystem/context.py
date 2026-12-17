"""Execution targets for PyTorch models."""

from collections.abc import Sequence
from dataclasses import dataclass
from os import environ

import torch
from torch import distributed
from torch.nn import DataParallel, Module
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True, init=False)
class Context:
    """Select a local device, multiple CUDA devices, or one device per distributed process.

    Distributed execution uses the caller's initialized default process group. The backend
    selects the torch.compile backend. Use None for eager execution without graph capture.
    """

    devices: tuple[torch.device, ...]
    distributed: bool
    backend: str | None

    def __init__(
        self,
        device: str | torch.device | None = None,
        *,
        devices: Sequence[str | torch.device] | None = None,
        distributed: bool = False,
        backend: str | None = "inductor",
    ) -> None:
        if devices is None:
            devices = ("cpu" if device is None else device,)
        elif device is not None:
            raise ValueError("Specify either device or devices")
        if isinstance(devices, str) or not devices:
            raise ValueError("devices must be a nonempty sequence of devices")
        targets = tuple(torch.device(target) for target in devices)
        if len(targets) > 1:
            if distributed:
                raise ValueError("Distributed execution requires one device per process")
            if any(target.type != "cuda" or target.index is None for target in targets):
                raise ValueError("Multiple devices require explicit CUDA indices")
            if len(set(targets)) != len(targets):
                raise ValueError("CUDA devices must be distinct")
        elif distributed:
            if targets[0].type not in ("cuda", "cpu"):
                raise ValueError("Distributed execution supports CPU or CUDA")
            if targets[0] == torch.device("cuda"):
                if "LOCAL_RANK" not in environ:
                    raise ValueError("Specify a CUDA index or set LOCAL_RANK")
                targets = (torch.device("cuda", int(environ["LOCAL_RANK"])),)
        object.__setattr__(self, "devices", targets)
        object.__setattr__(self, "distributed", distributed)
        object.__setattr__(self, "backend", backend)

    @property
    def device(self) -> torch.device:
        """The local device for inputs and optimizer construction."""
        return self.devices[0]

    def validate(self) -> None:
        """Check the execution environment before running user steps."""
        if self.distributed and (
            not distributed.is_available() or not distributed.is_initialized()
        ):
            raise RuntimeError("Initialize a PyTorch process group before distributed compilation")
        for device in self.devices:
            if device.type == "cuda" and (
                not torch.cuda.is_available()
                or (device.index is not None and device.index >= torch.cuda.device_count())
            ):
                raise RuntimeError(f"Requested device {device} is unavailable")

    def wrap(self, network: Module) -> Module:
        """Compile and parallelize an already placed network."""
        if isinstance(network, (DataParallel, DistributedDataParallel)):
            raise ValueError("Pass an unwrapped network to the compiler")
        if len(self.devices) > 1:
            # Replicas shallow-copy attributes. A compiled bound method on the inner
            # network would still reference the primary device on every replica.
            network = DataParallel(network, device_ids=[device.index for device in self.devices])
        if self.backend is not None:
            network.compile(backend=self.backend)
        if self.distributed:
            indices = [self.device.index] if self.device.type == "cuda" else None
            return DistributedDataParallel(network, device_ids=indices)
        return network
