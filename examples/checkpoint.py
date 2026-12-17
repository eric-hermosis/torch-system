"""Portable network checkpoints shared by the two example scripts."""

from argparse import Namespace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import torch

from examples.cli import is_primary


def prepare(model: Any, args: Namespace, dataset: str) -> None:
    """Start fresh, resume an epoch, or warm-start only the network."""
    optimizer = model.optimizer
    config = {
        "architecture": model.hash,
        "dataset": dataset,
        "batch_size": args.batch_size,
        "optimizer": type(optimizer).__name__,
        "defaults": dict(optimizer.defaults),
    }
    path = args.resume or Path("data/weights") / f"{model.name}-{uuid4().hex}.pth"
    if args.resume or args.weights:
        state = torch.load(args.resume or args.weights, map_location="cpu", weights_only=True)
        if args.resume:
            if state.get("config") != config:
                raise ValueError("Checkpoint configuration mismatch. Use --weights for a new run.")
            epoch = state.get("epoch")
            if type(epoch) is not int or epoch < 0:
                raise ValueError("Invalid checkpoint epoch")
            groups = state["optimizer"]["param_groups"]
            # Both examples use one fixed-rate parameter group, with no scheduler.
            if len(groups) != 1 or any(
                key not in groups[0] or groups[0][key] != value
                for key, value in optimizer.defaults.items()
            ):
                raise ValueError("Checkpoint optimizer parameter groups differ")
        model.unwrapped.load_state_dict(state["nn"])
        if args.resume:
            optimizer.load_state_dict(state["optimizer"])
            model.epoch = epoch
    model.checkpoint_path = path
    model.checkpoint_config = config
    if is_primary():
        print(f"Checkpoint: {path} | Starting epoch: {model.epoch}")


def save(model: Any) -> None:
    """Replace the last checkpoint only after the complete new file is closed."""
    path = model.checkpoint_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(
            {
                "epoch": model.epoch,
                "config": model.checkpoint_config,
                "nn": model.unwrapped.state_dict(),
                "optimizer": model.optimizer.state_dict(),
            },
            temp,
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
