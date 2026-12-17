from argparse import ArgumentParser
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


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


def loaders(args):
    if args.smoke:

        def dataset(train):
            shape = (3, 32, 32) if args.cifar else (1, 28, 28)
            generator = torch.Generator().manual_seed(int(train))
            return TensorDataset(torch.randn(5, *shape, generator=generator), torch.arange(5))
    elif args.cifar:
        from dataset import Images as dataset
    else:
        from dataset import Digits as dataset

    return tuple(
        DataLoader(
            dataset(train=train),
            batch_size=args.batch_size,
            shuffle=train,
            pin_memory=args.device == "cuda",
            num_workers=4 if args.device == "cuda" else 0,
        )
        for train in (True, False)
    )
