# torch-parametrize

`torch-parametrize` is a near drop-in replacement for PyTorch's
[`torch.nn.utils.parametrize`][pytorch-parametrize]. It stores parametrized
values in buffers that you must explicitly refresh after optimizer steps or
other parameter updates.

[pytorch-parametrize]: https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.parametrize.register_parametrization.html

## Motivation

The buffer-based design is intended to let parametrized models train with
TorchScript (`torch.jit.script`) and `torch.compile`. PyTorch's built-in API
installs a property that can evaluate the transformation on attribute access.
With `torch-parametrize`, the forward pass reads a tensor buffer, and the
training loop refreshes it between steps. A recurrent model can then reuse the
same parametrized weight across time steps. [PyTorch implementation][pytorch-getter]

- PyTorch's issue for scripting models with built-in parametrizations is
  [#60971](https://github.com/pytorch/pytorch/issues/60971).
- Historical `torch.compile` reports cover failures with weight normalization
  and spectral normalization. [#121304](https://github.com/pytorch/pytorch/issues/121304),
  [#112424](https://github.com/pytorch/pytorch/issues/112424)
- A recurrent-model report found that `parametrize.cached()` lost its
  performance benefit after `torch.export`. Exporting the refresh method as a
  separate entry point is a related concern for training after export.
  [#167645](https://github.com/pytorch/pytorch/issues/167645),
  [#167631](https://github.com/pytorch/pytorch/issues/167631)
- Other implementation issues concern parametrizing a parametrization itself
  and traversing buffers in modules that implement `Mapping`.
  [#65163](https://github.com/pytorch/pytorch/issues/65163),
  [#110959](https://github.com/pytorch/pytorch/issues/110959)

[pytorch-getter]: https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/parametrize.py

## Usage

Define the transformation as an `nn.Module` and register it on an existing
trainable `nn.Parameter`. The original parameter is available at
`model.parametrizations["weight"].original_parameter` in this example.

```python
import torch
from torch import Tensor, nn

from torch_parametrize import register_optimizer_hook, register_parametrization


class UpperTriangular(nn.Module):
    def forward(self, weight: Tensor) -> Tensor:
        return weight.triu()


model = nn.Linear(4, 4, bias=False)
register_parametrization(model, "weight", UpperTriangular())
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
register_optimizer_hook(optimizer, model)

optimizer.zero_grad()
loss = model(torch.randn(8, 4)).square().mean()
loss.backward()
optimizer.step()  # The hook refreshes the cached weight.
```

## Cache refreshes

When a gradient accumulates on the original parameter, the package marks the
cache stale and fills it with NaNs. Refresh it before the next forward pass.
`register_optimizer_hook` does this after each optimizer step for the supplied
modules and their descendants. For manual updates, call
`update_parametrizations(model)` after modifying the original parameter or after
a device or dtype conversion such as `model.to(...)`. You can also use
`with cached(model):` around an update to refresh on context exit.

Registering another transformation on the same parameter appends it to the
chain. Transformations run in registration order. During a refresh, the optional
`right_inverse` methods run in reverse order to update the original parameter.
If any right inverse is missing or returns `None`, the refresh skips that
update. By default, the transformed tensor and any tensor returned by a right
inverse must preserve the original shape and dtype. Pass `unsafe=True` to skip
those checks.

## Compatibility and tests

The package requires Python 3.12 or newer and PyTorch 2.9 or newer. The test
suite exercises training with `torch.compile` and with TorchScript where
available, including after saving and loading a scripted model. The training
tests for `torch.export` are marked as expected failures.
`remove_parametrizations` currently raises `NotImplementedError`.

The package is part of the imtskit uv workspace. Run its tests from this
directory. The package's `pyproject.toml` also defines a tox matrix for testing
across Python and PyTorch versions.

```sh
timeout 30s uv run pytest -p no:rerunfailures tests
```
