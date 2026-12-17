### Model configuration fingerprints

Register a class before constructing instances. `getarguments` returns a copy of the explicitly supplied arguments. The default `gethash` includes the qualified class name, registered name and normalized arguments with defaults. It ignores keyword order and distinguishes nested registered classes. It does not include model weights or training state.

The `v2-` format accepts primitive values, dictionaries, lists, tuples, sets, enums, paths, PyTorch devices and dtypes, and registered objects. Exclude runtime resources such as optimizer parameters. Repeating the same registration is safe. Changing the name or exclusions on an already registered class raises an error.

For historical checkpoint names, call `gethash(obj, version=1)` using the original argument order and original set of explicit defaults. A legacy fingerprint alone cannot establish whether an optimizer can be restored.

Example:
```python
from torch import Tensor
from torch.nn import Module
from torch.nn import Linear, Dropout
from torch.nn import ReLU
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torchsystem.registry import register, getarguments, gethash

class MLP(Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float, activation: Module):
        super().__init__()
        self.input_layer = Linear(input_size, hidden_size, bias=True)
        self.dropout = Dropout(dropout)
        self.activation = activation
        self.output_layer = Linear(hidden_size, output_size)
    
    def forward(self, features: Tensor):
        features = self.input_layer(features)
        features = self.dropout(features)
        features = self.activation(features)
        features = self.output_layer(features)
        return features 

register(ReLU)
register(MLP)
register(CrossEntropyLoss)
register(Adam, excluded_args=[0])

model = MLP(784, 256, 10, dropout=0.5, activation=ReLU())
criterion = CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

print(gethash(model))
print(getarguments(model))
print(getarguments(criterion))
print(getarguments(optimizer))
```

### Retrieve your models from the registry.

You can also register classes in a `Registry` object. This will allow you to retrieve the classes by their name. This is
useful for example when you want to load a model from a configuration file, or you want to expose them through a REST API.

Example:
```python

from torchsystem.registry import Registry
from torch.nn import GLU

registry = Registry()
registry.register(MLP)
registry.register(GLU)

model_type = registry.get('MLP')
model = model_type(784, 256, 10, dropout=0.5, activation=ReLU())
avaliables = registry.keys()
print(avaliables) # ['MLP', 'GLU']
for model in avaliables: 
    print(registry.signature(model))

# {'input_size': int, 'hidden_size': int, 'output_size': int, 'dropout': float, 'activation': 'Module'}
# {'input_size': int, 'hidden_size': int, 'output_size': int, 'dropout': float, 'activation': 'Module'}
```

::: torchsystem.registry.accessors
    handler: python
    options:
      show_root_heading: false
      show_source: false