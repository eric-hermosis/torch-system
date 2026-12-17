from torch import Tensor


class Metrics:
    def __init__(self):
        self.reset()

    def update(self, loss: Tensor, predictions: Tensor, targets: Tensor):
        self.loss = self.loss + loss.detach() * len(targets)
        self.correct = self.correct + (predictions == targets).sum()
        self.count += len(targets)

    def compute(self) -> dict[str, Tensor]:
        if not self.count:
            raise ValueError("Cannot compute metrics from an empty loader")
        return {"loss": self.loss / self.count, "accuracy": self.correct / self.count}

    def reset(self):
        self.loss = 0
        self.correct = 0
        self.count = 0
