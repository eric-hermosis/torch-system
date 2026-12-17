from argparse import Namespace

from src.classifier import Classifier
from src.training import provider
from torch.nn import CrossEntropyLoss, Module
from torch.optim import SGD

from examples.checkpoint import prepare
from torchsystem import Compiler, Context, Depends
from torchsystem.compiler import current_context

compiler = Compiler[Classifier](provider=provider)


@compiler.step
def build_model(
    network: Module, arguments: Namespace, context: Context = Depends(current_context)
) -> tuple[Classifier, Namespace]:
    # Moving the network can replace parameters. Build the optimizer afterwards.
    network.to(context.device)
    optimizer = SGD(network.parameters(), lr=arguments.lr)
    return Classifier(network, CrossEntropyLoss(), optimizer), arguments


@compiler.step
def restore(classifier: Classifier, arguments: Namespace) -> Classifier:
    prepare(classifier, arguments, "synthetic-MNIST" if arguments.smoke else "MNIST")
    return classifier
