import sys
from logging import INFO, basicConfig
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from model import ViT
from src import persistence, training
from src.compilation import compiler

from examples.cli import execution, loaders, options, set_epoch
from torchsystem.registry import register

if __name__ == "__main__":
    args = options(epochs=250, cifar=True)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    basicConfig(level=INFO)
    register(ViT)
    with execution(args) as context:
        training.provider.override(training.device, lambda: str(context.device))
        training.producer.register(persistence.consumer)

        depths = [args.layers] if args.layers else ([1] if args.smoke else [3, 6, 9])
        for depth in depths:
            network = ViT(
                patch_size=4,
                input_channels=3,
                image_size=32,
                model_dimension=128,
                ffn_hidden_dimension=256,
                number_of_heads=4,
                number_of_layers=depth,
                number_of_classes=10,
            )
            classifier = compiler.compile(network, args, context=context)
            train, evaluation = loaders(args)
            for _ in range(args.epochs):
                set_epoch(train, classifier.epoch)
                training.train(classifier, train)
                training.evaluate(classifier, evaluation)
