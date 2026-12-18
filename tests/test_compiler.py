from torch import Tensor, argmax, compile, tensor, zeros
from torch.nn import CrossEntropyLoss, Dropout, Flatten, Linear, Module, ReLU, Sequential
from torch.optim import Adam, Optimizer

from torchsystem.compiler import Compiler, Depends
from torchsystem.domain import Aggregate


class MLP(Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float = 0.5):
        super(MLP, self).__init__()
        self.layers = Sequential(
            Flatten(),
            Linear(input_size, hidden_size),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_size, output_size),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


class Classifier(Aggregate):
    def __init__(self, model: Module, criterion: Module, optimizer: Optimizer):
        super().__init__()
        self.epoch = 0
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer

    def forward(self, input: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        output = self.model(input)
        return argmax(output, dim=1), self.criterion(output, targets)


def device():
    return "cpu"


def epochs(): ...


compiler = Compiler[Classifier]()


@compiler.step
def build_model(nn: Module, criterion: Module, optimizer: Optimizer) -> Classifier:
    return Classifier(nn, criterion, optimizer)


@compiler.step
def move_to_device(classifier: Classifier, device: str = Depends(device)) -> Classifier:
    return classifier.to(device)


@compiler.step
def compile_model(classifier: Classifier) -> Classifier:
    classifier.model = compile(classifier.model, backend="eager")
    return classifier


@compiler.step
def retrieve_epoch(classifier: Classifier, epoch: int = Depends(epochs)) -> Classifier:
    classifier.epoch = epoch
    return classifier


def test_compiler(monkeypatch):
    nn = MLP(28 * 28, 128, 10)
    criterion = CrossEntropyLoss()
    optimizer = Adam(nn.parameters(), lr=0.01)
    monkeypatch.setitem(compiler.dependency_overrides, epochs, lambda: 10)
    classifier = compiler.compile(nn, criterion, optimizer)
    assert isinstance(classifier, Classifier)
    assert classifier.epoch == 10
    predictions, loss = classifier(zeros(2, 28, 28), tensor([0, 1]))
    assert predictions.shape == (2,)
    assert loss.isfinite().item()
