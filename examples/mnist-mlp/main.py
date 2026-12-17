import sys
from pathlib import Path

# Make the shared example helpers available when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model import MLP
from src import checkpoints, logs, training
from src.compilation import compiler
from torch.nn import CrossEntropyLoss
from torch.optim import SGD

from examples.cli import loaders, options
from torchsystem import registry

if __name__ == "__main__":
    args = options(epochs=5)
    registry.register(MLP)
    training.provider.override(training.device, lambda: args.device)
    training.producer.register(checkpoints.consumer)
    checkpoints.publisher.register(logs.subscriber)

    nn = MLP(input_size=784, hidden_size=256, output_size=10, dropout=0.5).to(args.device)
    optimizer = SGD(nn.parameters(), lr=args.lr)
    classifier = compiler.compile(nn, CrossEntropyLoss(), optimizer, args)
    train, evaluation = loaders(args)
    with checkpoints.publisher:
        for _ in range(args.epochs):
            training.train(classifier, train)
            training.evaluate(classifier, evaluation)
