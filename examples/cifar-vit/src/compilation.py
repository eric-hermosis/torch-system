from src.classifier import Classifier
from src.training import device, provider
from torch.nn import Module
from torch.optim import Optimizer

from examples.checkpoint import prepare
from torchsystem import Depends
from torchsystem.compiler import Compiler, compile

compiler = Compiler[Classifier](provider=provider)


@compiler.step
def build_model(nn: Module, criterion: Module, optimizer: Optimizer, args):
    classifier = Classifier(nn, criterion, optimizer)
    prepare(classifier, args, "synthetic-CIFAR10" if args.smoke else "CIFAR10")
    return classifier


@compiler.step
def compile_model(classifier: Classifier, device: str = Depends(device)):
    return compile(classifier) if device != "cpu" else classifier
