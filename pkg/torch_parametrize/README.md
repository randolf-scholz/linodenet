# torch-parametrize

[Motivation](#motivation) |
[Installation](#installation) |
[Examples](#examples) |
[API](#differences-from-torchnnutilsparametrize) |
[Performance](#performance) |
[Limitations](#limitations) |
[Development](#development) |
[License](#license)

Cached parametrizations for PyTorch: an alternative to
[`torch.nn.utils.parametrize`][torch-parametrize] that refreshes each weight
once
per optimizer step instead of computing it on every access. Works with
`torch.compile` and TorchScript.

[torch-parametrize]: https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.parametrize.register_parametrization.html

## Motivation

A parametrization computes a constrained weight, such as a skew-symmetric
matrix, from an unconstrained parameter. PyTorch's `torch.nn.utils.parametrize`
does this on every access to the weight, which causes two problems:

- **It is incompatible with `torch.jit.script`.** Running a scripted model
  raises
  `RuntimeError: Parametrization is not working with scripting`
  ([pytorch#60971](https://github.com/pytorch/pytorch/issues/60971)).
- **Its caching does not compose.** By default, the transformation runs on every
  access, and `torch.compile` only removes some of the duplicates.
  `parametrize.cached()` avoids this, but only if it encloses every use of the
  weight: a layer that uses it in its own `forward` is still recomputed on each
  call.

`torch-parametrize` stores the weight in a buffer instead. The forward pass only
reads this buffer, and you refresh it after each optimizer step.

## Installation

```sh
pip install torch-parametrize
```

Requires Python 3.12 or newer and PyTorch 2.9 or newer.

## Examples

### Training a compiled model

Write the transformation as an `nn.Module`, register it on a parameter, and
refresh the cached weight after each optimizer step:

```python
import torch
from torch import Tensor, nn

from torch_parametrize import cached, register_parametrization


class Skew(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        a = x.triu(1)
        return a - a.mT


model = nn.Linear(4, 4, bias=False)
register_parametrization(model, "weight", Skew())
compiled = torch.compile(model)  # torch.jit.script(model) also works
optimizer = torch.optim.SGD(compiled.parameters(), lr=0.1)

for _ in range(5):
    x, y = torch.randn(8, 4), torch.randn(8, 4)

    # Refreshes the cached weight when the block ends.
    # Alternative: call `register_optimizer_hook(optimizer, compiled)` once before the loop.
    with cached(compiled):
        optimizer.zero_grad()
        loss = nn.functional.mse_loss(compiled(x), y)
        loss.backward()
        optimizer.step()
```

TorchScript is deprecated and missing from some newer PyTorch builds.

### Reusing a weight across time steps

A recurrent model uses the same weight at every time step. PyTorch's version
evaluates the transformation each time, while `torch-parametrize` reads the
cached result:

```python
import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

import torch_parametrize


class CountingSkew(nn.Module):
    calls = 0

    def forward(self, x: Tensor) -> Tensor:
        self.calls += 1
        a = x.triu(1)
        return a - a.mT


def count_calls(register) -> int:
    cell = nn.Linear(4, 4, bias=False)
    skew = CountingSkew()
    register(cell, "weight", skew)

    skew.calls = 0  # ignore the calls made during registration
    h = torch.randn(1, 4)
    for _ in range(100):
        h = cell(h)
    return skew.calls


print(count_calls(parametrize.register_parametrization))  # 100
print(count_calls(torch_parametrize.register_parametrization))  # 0
```

Each refresh evaluates the transformation once, or twice if it defines
`right_inverse`, however long the sequence is.
PyTorch's `parametrize.cached()` context manager also avoids the repeated
evaluations, both in eager mode and with `torch.compile`.

## Differences from `torch.nn.utils.parametrize`

### API

| `torch.nn.utils.parametrize`           | Supported | Differences                                                                     |
|----------------------------------------|-----------|---------------------------------------------------------------------------------|
| `register_parametrization`             | ✅️        | only accepts parameters, not buffers                                            |
| `is_parametrized`                      | ✅️        | none                                                                            |
| `cached`                               | ✅️        | takes the modules as arguments: `cached(model)`; refreshes their caches on exit |
| `ParametrizationList`                  | ✅️        | `original` and `unsafe` are keyword-only; `original` must be an `nn.Parameter`  |
| `remove_parametrizations`              | ❌️        | parametrizations cannot be removed                                              |
| `transfer_parametrizations_and_params` | ❌️        | no equivalent                                                                   |
| `type_before_parametrizations`         | ❌️        | not needed: registration keeps the module's class, so use `type(module)`        |

### Additional API

| Name                                                    | Purpose                                                                                                  |
|---------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| `update_parametrizations(module) -> None`               | refreshes all caches in the module and its submodules                                                    |
| `register_optimizer_hook(optimizer, *modules) -> None`  | refreshes the modules' caches after every `optimizer.step()`                                             |
| `register_forward_pre_hook(module) -> RemovableHandle`  | refreshes outdated caches whenever `module(...)` is called                                               |
| `get_parametrizations(module) -> nn.ModuleDict \| None` | returns the module's own parametrizations by parameter name, or `None` if it has none                    |
| `evaluate_parametrizations(module, tensors) -> dict`    | replaces original parameters by the weights computed from them, for `torch.func.functional_call`         |
| `Surjection[X, Y]`                                      | protocol for transformations with `__call__(x: X) -> Y` and `right_inverse(y: Y) -> X \| None`           |
| `Parametrized`                                          | protocol for modules with a `parametrizations: nn.ModuleDict` attribute; `is_parametrized` narrows to it |

See [Refreshing the cache](#refreshing-the-cache) for when to use the first
three.

### Behavior

|                              | `torch.nn.utils.parametrize`        | `torch_parametrize`             |
|------------------------------|-------------------------------------|---------------------------------|
| Reading `model.weight`       | recomputes the weight               | reads a buffer                  |
| After changing the parameter | nothing to do                       | refresh the cache               |
| Assigning to `model.weight`  | updates the original parameter      | overwritten by the next refresh |
| `right_inverse`              | used on registration and assignment | used on every refresh           |
| `state_dict`                 | original parameter                  | original parameter              |

## Refreshing the cache

**The cache must be refreshed after every backward pass.** `loss.backward()`
marks it as stale and fills it with NaN, so a missed refresh gives NaN outputs
instead of silently using an outdated weight. There are four ways to refresh:

- `register_forward_pre_hook(model)` refreshes outdated caches when `model(...)` is
  called. This also covers gradient accumulation and optimizer steps skipped by
  `torch.amp.GradScaler`. Register it on the outermost module, after
  `torch.compile`. It does not run for other methods such as
  `model.encode(...)`,
  does not detect manual changes to a parameter, and does not support scripted
  models.
- `register_optimizer_hook(optimizer, model)` refreshes after each optimizer
  step. If the step is skipped, the cache stays stale.
- `update_parametrizations(model)` refreshes immediately. Call it after changing
  a parameter by hand, after `model.to(...)`, and between backward passes when
  accumulating gradients.
- `with cached(model): ...` refreshes when the block ends.

All four include submodules. Loading a `state_dict` and copying a model refresh
the caches automatically.

## Writing transformations

- Registering a second transformation on the same parameter appends it to the
  chain. Transformations are applied in registration order.
- `right_inverse` is optional. If every transformation in the chain defines it,
  each refresh also writes `right_inverse(weight)` back to the original
  parameter. Returning `None` skips this.
- Transformations must preserve shape and dtype. Pass `unsafe=True` to
  `register_parametrization` to skip this check.

## Performance

Median time in milliseconds for a full training step of a simple RNN with a
parametrized recurrent weight, including the cache refresh:

| Transformation          | Time steps | unparametrized | torch | torch with `cached()` | `torch_parametrize` |
|-------------------------|-----------:|---------------:|------:|----------------------:|--------------------:|
| skew-symmetric          |          1 |           0.11 |  0.13 |                  0.13 |                0.16 |
|                         |         10 |           0.46 |  0.62 |                  0.49 |                0.52 |
|                         |        100 |           3.69 |  5.20 |                  3.80 |                3.79 |
| orthogonal (Cayley map) |          1 |           0.13 |  0.22 |                  0.22 |                0.25 |
|                         |         10 |           0.49 |  1.27 |                  0.61 |                0.63 |
|                         |        100 |           3.85 | 11.26 |                  4.08 |                4.03 |

- The more often a weight is used per step, the larger the advantage over
  PyTorch's default.
- A well-placed `parametrize.cached()` is about as fast.
- If a weight is used only once per step, `torch_parametrize` is 14–23% slower
  here,
  because of the refresh.

Measured in eager mode with PyTorch 2.16 on one CPU thread, with hidden size 64
and batch size 32. `tests/test_benchmark.py` contains the orthogonal case with
100
time steps, in eager mode, with `torch.compile`, and with `torch.export`.

## Limitations

- Training a model exported with `torch.export` is not supported
  ([pytorch#167631](https://github.com/pytorch/pytorch/issues/167631)).
- Parametrizations cannot be removed once registered.
- A module cannot combine these parametrizations with ones from
  `torch.nn.utils.parametrize`.
- `torch.func.functional_call` ignores replacements for the original parameter,
  because the forward pass only reads the cache. The output does not change and no
  gradients reach the replacement. Compute the weights first:
  `functional_call(model, evaluate_parametrizations(model, params), args)`.
  This does not support sharing one transformation with parameters or buffers of its
  own between several weights.
- Parameters that are frozen during registration are not tracked if they are
  unfrozen later. Refresh them explicitly.

## Background

Other PyTorch issues that motivated the design:

- `torch.compile` with weight and spectral normalization:
  [#121304](https://github.com/pytorch/pytorch/issues/121304),
  [#112424](https://github.com/pytorch/pytorch/issues/112424)
- `parametrize.cached()` losing its benefit after `torch.export`:
  [#167645](https://github.com/pytorch/pytorch/issues/167645)

## Development

The package is developed in the
[imtskit](https://github.com/randolf-scholz/imtskit) repository. From
`pkg/torch_parametrize`, run the tests with:

```sh
uv run pytest tests
```

`uv run tox` runs them across the supported Python and PyTorch versions. To run
the benchmark:

```sh
uv run pytest tests/test_benchmark.py --benchmark-enable
```

## License

Apache-2.0
