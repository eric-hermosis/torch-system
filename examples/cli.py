from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from os import environ
from pathlib import Path

import torch
from torch import Tensor, distributed
from torch.utils.data import DataLoader, Dataset, DistributedSampler, TensorDataset

from torchsystem import Context


def options(epochs, *, cifar=False):
    parser = ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="One CPU epoch on synthetic data")
    parser.add_argument("--epochs", type=int, default=epochs, help="Additional epochs")
    parser.add_argument("--lr", type=float, default=0.001)
    restore = parser.add_mutually_exclusive_group()
    restore.add_argument("--resume", type=Path, help="Continue a matching checkpoint in place")
    restore.add_argument("--weights", type=Path, help="Start a new run from saved network weights")
    if cifar:
        parser.add_argument("--layers", type=int, help="Train a single ViT depth")
    args = parser.parse_args()
    if args.epochs <= 0 or (cifar and args.layers is not None and args.layers <= 0):
        parser.error("Epochs and layers must be positive")
    if args.smoke:
        args.epochs = 1
    if cifar and not args.smoke and (args.resume or args.weights) and not args.layers:
        parser.error("Specify --layers when loading a ViT checkpoint")
    args.cifar = cifar
    args.batch_size = 4 if args.smoke else 256
    args.device = "cpu" if args.smoke or not torch.cuda.is_available() else "cuda"
    return args


@contextmanager
def execution(arguments: Namespace) -> Iterator[Context]:
    """The script owns the group for the full training run, including evaluation."""
    multiple_processes = int(environ.get("WORLD_SIZE", "1")) > 1
    using_cuda = arguments.device == "cuda"
    context = Context(
        arguments.device,
        distributed=multiple_processes,
        backend="inductor" if using_cuda else None,
    )
    if multiple_processes:
        if using_cuda:
            torch.cuda.set_device(context.device)
        distributed.init_process_group("nccl" if using_cuda else "gloo")
    try:
        yield context
    finally:
        if multiple_processes:
            distributed.destroy_process_group()


def distributed_active() -> bool:
    return distributed.is_available() and distributed.is_initialized()


def is_primary() -> bool:
    return not distributed_active() or distributed.get_rank() == 0


def average_training_metrics(results: dict[str, Tensor]) -> dict[str, Tensor]:
    """DistributedSampler gives every training worker the same number of samples."""
    if distributed_active():
        for value in results.values():
            distributed.all_reduce(value)
            value.div_(distributed.get_world_size())
    return results


def set_epoch(loader: DataLoader, epoch: int) -> None:
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)


def loaders(args: Namespace) -> tuple[DataLoader, DataLoader]:
    if args.smoke:

        def dataset(train: bool) -> TensorDataset:
            shape = (3, 32, 32) if args.cifar else (1, 28, 28)
            generator = torch.Generator().manual_seed(int(train))
            return TensorDataset(torch.randn(5, *shape, generator=generator), torch.arange(5))
    elif args.cifar:
        from dataset import Images as dataset
    else:
        from dataset import Digits as dataset

    # Let rank zero finish any downloads before other processes open the datasets.
    if not is_primary():
        distributed.barrier()
    training = dataset(train=True)
    evaluation = dataset(train=False)
    if distributed_active() and is_primary():
        distributed.barrier()

    def loader(data: Dataset, train: bool) -> DataLoader:
        # Evaluate the full dataset on each rank to avoid padding validation samples.
        sampler = DistributedSampler(data) if train and distributed_active() else None
        using_cuda = args.device == "cuda"
        return DataLoader(
            data,
            batch_size=args.batch_size,
            sampler=sampler,
            shuffle=train and sampler is None,
            pin_memory=using_cuda,
            num_workers=4 if using_cuda else 0,
            multiprocessing_context="spawn" if using_cuda else None,
        )

    return loader(training, True), loader(evaluation, False)
