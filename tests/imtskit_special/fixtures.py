r"""Shared registration tests for Python and C++ operators."""

__all__ = [
    "SOLVER_BACKENDS",
    "Inputs",
    "Operator",
    "TestOperatorRegistration",
]


from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo import reset_code
from torch._dynamo.compiled_autograd import _enable as enable_compiled_autograd
from torch._ops import OpOverload, OpOverloadPacket
from torch.compiler import config as compiler_config
from torch.library import CustomOpDef

from tests.testing import DEVICES

type Inputs = tuple[tuple[Any, ...], dict[str, Any]]
type Outputs = Tensor | tuple[Tensor, ...]
type Operator = OpOverload | OpOverloadPacket | CustomOpDef | Callable[..., Outputs]

# On CUDA, only `cudagraphs` runs `torch.while_loop` without synchronizing. On the CPU, it
#   does not compile anything.
SOLVER_BACKENDS = {"cpu": "inductor", "cuda": "cudagraphs"}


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
    def model(self, op: Operator) -> Iterator[nn.Module]:
        r"""Override to exercise a public wrapper with the same calling convention."""
        # Each operator and device specializes the same forward code object.
        reset_code(_OperatorModule.forward.__code__)
        # AOTAutograd can reuse a graph traced before the native library was rebuilt.
        tag = compiler_config.cache_key_tag
        try:
            for library in torch.ops.loaded_libraries:
                path = Path(library)
                if path.name == "libimtskit_special.so":
                    compiler_config.cache_key_tag = f"{tag}:{path.stat().st_mtime_ns}"
            yield _OperatorModule(op)
        finally:
            compiler_config.cache_key_tag = tag

    @pytest.fixture
    def backend(self) -> str:
        r"""Override to compile with another backend than Inductor."""
        return "inductor"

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

    def test_inference_mode(self, model: nn.Module, inputs: Inputs) -> None:
        r"""Check that bypassing autograd dispatch preserves the eager result."""
        args, kwargs = inputs
        with torch.no_grad():
            expected = model(*args, **kwargs)
        with torch.inference_mode():
            actual = model(*args, **kwargs)
        torch.testing.assert_close(actual, expected)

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
    def test_compiled_forward(
        self, model: nn.Module, inputs: Inputs, backend: str
    ) -> None:
        r"""Check that the forward pass compiles and runs without graph breaks."""
        args, kwargs = inputs
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        actual = compiled(*args, **kwargs)
        expected = model(*args, **kwargs)
        torch.testing.assert_close(actual, expected)

    def test_compiled_backward(
        self, model: nn.Module, inputs: Inputs, backend: str
    ) -> None:
        r"""Check AOTAutograd and direct capture of the eager and compiled backward."""
        expected = self._backward(model, inputs)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(self._backward(compiled, inputs), expected)
        with enable_compiled_autograd(torch.compile(backend=backend, fullgraph=True)):
            torch.testing.assert_close(self._backward(model, inputs), expected)
            torch.testing.assert_close(self._backward(compiled, inputs), expected)

    @pytest.mark.parametrize("strict", [True, False])
    @torch.no_grad()
    def test_export(self, model: nn.Module, inputs: Inputs, *, strict: bool) -> None:
        r"""Compare the exported graph with eager execution."""
        args, kwargs = inputs
        exported = torch.export.export(model, args, kwargs, strict=strict).module()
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
