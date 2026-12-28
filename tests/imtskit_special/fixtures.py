r"""Shared registration tests for Python and C++ operators."""

__all__ = [
    "Inputs",
    "Operator",
    "TestOperatorRegistration",
]


from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo.compiled_autograd import _enable as enable_compiled_autograd
from torch._ops import OpOverload, OpOverloadPacket
from torch.library import CustomOpDef

from tests.testing import DEVICES

type Inputs = tuple[tuple[Any, ...], dict[str, Any]]
type Outputs = Tensor | tuple[Tensor, ...]
type Operator = OpOverload | OpOverloadPacket | CustomOpDef | Callable[..., Outputs]


class _OperatorModule(nn.Module):
    def __init__(self, op: Operator) -> None:
        super().__init__()
        self.op = op

    def forward(self, *args: Any, **kwargs: Any) -> Outputs:
        return self.op(*args, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
class TestOperatorRegistration(ABC):
    r"""Check dispatcher registration and agreement with eager execution.

    Implement the `op` fixture and `make_inputs`. Supply
    deterministic examples, including explicit warm starts for iterative methods.
    Keep mathematical correctness and numerical gradcheck in the concrete suite.

    Pytest combines each implementation with every device. For example:

    ```python
    @pytest.fixture(
        params=[torch.ops.imtskit_special.spectral_norm.default, spectral_norm_py],
        ids=["cpp", "python"],
    )
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param
    ```
    """

    @pytest.fixture
    @abstractmethod
    def op(self, request: pytest.FixtureRequest) -> Operator:
        r"""Return a registered operator or a Python fallback."""

    @abstractmethod
    def make_inputs(self, device: str) -> Inputs:
        r"""Return fresh (args, kwargs) with differentiable leaf tensors requiring grad."""

    @pytest.fixture
    def inputs(self, device: str) -> Inputs:
        return self.make_inputs(device)

    @pytest.fixture
    def model(self, op: Operator) -> nn.Module:
        r"""Override to exercise a public wrapper with the same calling convention."""
        return _OperatorModule(op)

    def export_inputs(self, inputs: Inputs) -> Iterable[Inputs]:
        r"""Include additional shape-compatible examples to exercise data-dependent branches."""
        yield inputs

    def grad_outputs(self, outputs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
        r"""Return one cotangent per output. Use None to omit an output from backward."""
        return tuple(
            torch.full_like(y, 2) if y.requires_grad else None for y in outputs
        )

    def test_opcheck(self, op: Operator, inputs: Inputs) -> None:
        r"""Check the schema, autograd registration, fake kernel and AOT dispatch."""
        if not isinstance(op, (OpOverload, OpOverloadPacket, CustomOpDef)):
            pytest.skip("opcheck requires a registered operator")
        args, kwargs = inputs
        torch.library.opcheck(op, args, kwargs)

    def _backward(
        self, fn: Callable[..., Outputs], inputs: Inputs
    ) -> tuple[Tensor | None, ...]:
        args, kwargs = inputs
        leaves = [
            x
            for x in (*args, *kwargs.values())
            if isinstance(x, Tensor) and x.requires_grad
        ]
        if not leaves:
            pytest.skip("Forward-only example")

        for x in leaves:
            x.grad = None
        result = fn(*args, **kwargs)
        outputs = (result,) if isinstance(result, Tensor) else result
        grads = self.grad_outputs(outputs)
        selected = [
            (y, g) for y, g in zip(outputs, grads, strict=True) if g is not None
        ]
        assert selected, "Expected at least one differentiable output"
        tensors, cotangents = zip(*selected, strict=True)
        torch.autograd.backward(tensors, cotangents)
        assert any(x.grad is not None for x in leaves)
        return tuple(x.grad for x in leaves)

    @torch.no_grad()
    def test_compiled_forward(self, model: nn.Module, inputs: Inputs) -> None:
        r"""Check that the forward pass compiles and runs without graph breaks."""
        compiled = torch.compile(model, fullgraph=True)
        for args, kwargs in self.export_inputs(inputs):
            actual = compiled(*args, **kwargs)
            expected = model(*args, **kwargs)
            torch.testing.assert_close(actual, expected)

    def test_compiled_backward(self, model: nn.Module, inputs: Inputs) -> None:
        r"""Check AOTAutograd and direct capture of the eager and compiled backward."""
        expected = self._backward(model, inputs)
        compiled = torch.compile(model, fullgraph=True)
        torch.testing.assert_close(self._backward(compiled, inputs), expected)
        with enable_compiled_autograd(torch.compile(fullgraph=True)):
            torch.testing.assert_close(self._backward(model, inputs), expected)
            torch.testing.assert_close(self._backward(compiled, inputs), expected)

    @pytest.mark.parametrize("strict", [True, False])
    @torch.no_grad()
    def test_export(self, model: nn.Module, inputs: Inputs, *, strict: bool) -> None:
        r"""Compare a single exported graph with eager execution across examples."""
        args, kwargs = inputs
        exported = torch.export.export(model, args, kwargs, strict=strict).module()
        for args, kwargs in self.export_inputs(inputs):
            actual = exported(*args, **kwargs)
            expected = model(*args, **kwargs)
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("strict", [True, False])
    def test_export_backward(
        self, model: nn.Module, inputs: Inputs, *, strict: bool
    ) -> None:
        r"""Compare input gradients through the exported module with eager gradients."""
        args, kwargs = inputs
        expected = self._backward(model, inputs)
        exported = torch.export.export(model, args, kwargs, strict=strict).module()
        torch.testing.assert_close(self._backward(exported, inputs), expected)
