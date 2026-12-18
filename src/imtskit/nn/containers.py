r"""Generic types for PyTorch modules."""

__all__ = [
    "Constant",
    "ModuleMapping",
    "ModuleSequence",
]

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import Module

from torch_parametrize import ModuleMapping, ModuleSequence


class Constant(Module):
    r"""Module that returns a constant tensor, optionally learnable.

    The input is ignored. The stored tensor is returned directly, without copying
    or broadcasting it. Its gradient is enabled only when `learnable=True`.
    """

    value: Tensor
    r"""PARAM: Constant tensor returned by the module."""

    def __init__(
        self,
        value: Tensor | float,
        /,
        *,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        match value:
            case float(value) | int(value):
                self.value = nn.Parameter(
                    torch.as_tensor(value), requires_grad=learnable
                )
            case Tensor() as tensor:
                self.value = nn.Parameter(tensor, requires_grad=learnable)
            case _:
                raise TypeError(f"Expected float, int, or tensor, got {type(value)!r}")

    def forward(self, _: Any = None, /) -> Tensor:
        return self.value
