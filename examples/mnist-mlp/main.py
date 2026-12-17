import sys
from pathlib import Path

# Make the shared example helpers available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model import MLP
from src import checkpoints, logs, training
from src.compilation import compiler

from examples.cli import execution, loaders, options, set_epoch
from torchsystem import registry

if __name__ == "__main__":
    args = options(epochs=5)
    registry.register(MLP)
    with execution(args) as context:
        training.provider.override(training.device, lambda: str(context.device))
        training.producer.register(checkpoints.consumer)
        checkpoints.publisher.register(logs.subscriber)

        network = MLP(input_size=784, hidden_size=256, output_size=10, dropout=0.5)
        classifier = compiler.compile(network, args, context=context)
        train, evaluation = loaders(args)
        with checkpoints.publisher:
            for _ in range(args.epochs):
                set_epoch(train, classifier.epoch)
                training.train(classifier, train)
                training.evaluate(classifier, evaluation)
