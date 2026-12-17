from torch import Tensor, argmax
from torch.nn import Module
from torch.optim import Optimizer
from src.metrics import Metrics
from torchsystem import Aggregate
from torchsystem.registry import gethash, getname


class Classifier(Aggregate):
    def __init__(self, network: Module, criterion: Module, optimizer: Optimizer) -> None:
        super().__init__(network)
        self.epoch = 0
        self.criterion = criterion
        self.optimizer = optimizer
        self.name = getname(network)
        self.hash = gethash(network)
        self.metrics = Metrics()

    def loss(self, outputs: Tensor, targets: Tensor) -> Tensor:
        return self.criterion(outputs, targets)

    def fit(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.loss(outputs, targets)
        loss.backward()
        self.optimizer.step()
        return argmax(outputs, dim=1), loss

    def evaluate(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        outputs = self(inputs)
        return argmax(outputs, dim=1), self.loss(outputs, targets)
