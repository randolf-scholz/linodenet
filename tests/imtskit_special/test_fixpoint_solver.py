import gc
import subprocess
import sys
from copy import deepcopy
from enum import StrEnum
from pathlib import Path
from typing import Any
from weakref import ref

import pytest
import torch
from pytest_xfail import xfail
from torch import Tensor, nn
from torch._dynamo.compiled_autograd import _enable as enable_compiled_autograd
from torch._dynamo.exc import UncapturedHigherOrderOpError
from torch.nn import functional as F

from imtskit_special.fallbacks.fixpoint_solver import FixpointSolver
from tests.testing import DEVICES, TestSuite

from .fixtures import Inputs, Operator, TestOperatorRegistration


class Mode(StrEnum):
    EAGER = "eager"
    COMPILE_FORWARD = "compile-forward"
    COMPILE_BACKWARD = "compile-backward"


class AffineFlow(nn.Module):
    r"""Owns a solver for $x = xAᵀ + b + y$ that is bound to its own method."""

    steps: Tensor
    scale: Tensor

    def __init__(
        self, weight: Tensor, bias: Tensor, /, *, name: str | None = None
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)
        self.register_buffer("steps", torch.tensor(1))  # not differentiable
        self.register_buffer("scale", torch.ones_like(bias))
        self.solver = FixpointSolver(
            self.step, maxiter=512, atol=1e-12, rtol=0.0, name=name
        )

    def step(self, x: Tensor, y: Tensor, /) -> Tensor:
        return self.scale * F.linear(x, self.weight, self.bias) + self.steps * y

    # Note: Strict export does not support positional-only arguments.
    def forward(self, y: Tensor) -> Tensor:
        return self.solver(torch.zeros_like(y), y)


def make_flow(*, device: str = "cpu", name: str | None = None) -> AffineFlow:
    torch.manual_seed(0)
    weight = torch.randn(3, 3, device=device, dtype=torch.float64)
    weight *= 0.9 / torch.linalg.matrix_norm(weight, ord=2)
    bias = torch.randn(3, device=device, dtype=torch.float64)
    return AffineFlow(weight, bias, name=name).to(device)


def make_input(*, device: str = "cpu") -> Tensor:
    return torch.ones(5, 3, device=device, dtype=torch.float64, requires_grad=True)


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture(params=["function", "method"])
    def op(self, request: pytest.FixtureRequest, device: str) -> Operator:
        match request.param:
            case "function":
                return FixpointSolver(F.linear, event_ndim=(1, 2, 1))
            case _:
                return make_flow(device=device)

    @pytest.fixture
    def inputs(self, op: Operator, device: str) -> Inputs:
        if isinstance(op, AffineFlow):
            return (make_input(device=device),), {}
        return self.make_inputs(device)

    def make_inputs(self, device: str) -> Inputs:
        x0 = torch.zeros(2, 2, device=device)
        weight = x0.new_tensor([[0.5, 0.125], [0.0, 0.25]], requires_grad=True)
        bias = x0.new_tensor([1.0, -0.5], requires_grad=True)
        return (x0, weight, bias), {}

    def test_compiled_backward(self, model: nn.Module, inputs: Inputs) -> None:
        r"""Like the base test, but the last combination fails due to a PyTorch bug."""
        expected = self._backward(model, inputs)
        compiled = torch.compile(model, fullgraph=True)
        torch.testing.assert_close(self._backward(compiled, inputs), expected)
        with enable_compiled_autograd(torch.compile(fullgraph=True)):
            torch.testing.assert_close(self._backward(model, inputs), expected)
            with xfail(
                True,
                reason="Compiled autograd cannot trace a `torch.while_loop` in a compiled"
                " backward that ran before (`_LazyGraphModule._lazy_forward`).",
            ):
                torch.testing.assert_close(self._backward(compiled, inputs), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_opcheck(device: str) -> None:
    r"""Check the schema, autograd registration, fake kernel and AOT dispatch."""
    flow = make_flow(device=device)
    y = make_input(device=device)
    state = [*flow.parameters(), *flow.buffers()]
    tensors = [torch.zeros_like(y), y.detach()]
    options = (torch.tensor(512), y.new_tensor(1e-12), y.new_tensor(0.0))
    args = (y, tensors, [t.detach() for t in state], *options)
    torch.library.opcheck(flow.solver._implicit_op, args)  # ruff: ignore[SLF001]


class TestFixpointSolver(TestSuite):
    # Trace `loss.backward()`, so that forward and backward compile into one graph.
    DYNAMO_OPTIONS = {"trace_autograd_ops": True, "compiled_autograd": False}

    def assert_exact(
        self, flow: Any, x: Tensor, y: Tensor, /, *, scale: float = 1.0
    ) -> None:
        r"""Compare with $x = (s⋅b + y)(𝕀 - s⋅A)⁻ᵀ$ and the gradients of $‖x‖²$."""
        weight, bias, y_ref = (
            t.detach().clone().requires_grad_() for t in (flow.weight, flow.bias, y)
        )
        eye = torch.eye(3, dtype=y.dtype, device=y.device)
        x_ref = torch.linalg.solve(eye - scale * weight, (y_ref + scale * bias).mT).mT
        x_ref.square().sum().backward()
        self.assert_close(x.detach(), x_ref.detach(), atol=1e-9, rtol=1e-9)
        for actual, expected in [(flow.weight, weight), (flow.bias, bias), (y, y_ref)]:
            assert actual.grad is not None
            assert expected.grad is not None
            self.assert_close(actual.grad, expected.grad, atol=1e-8, rtol=1e-8)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("mode", list(Mode), ids=str)
    def test_closed_form(self, mode: Mode, device: str) -> None:
        flow = make_flow(device=device)
        y = make_input(device=device)

        def forward_backward(y: Tensor) -> Tensor:
            x = flow(y)
            x.square().sum().backward()
            return x.detach()

        match mode:
            case Mode.EAGER:
                x = forward_backward(y)
            case Mode.COMPILE_FORWARD:
                x = torch.compile(flow, fullgraph=True)(y)
                x.square().sum().backward()
            case Mode.COMPILE_BACKWARD:
                with torch._dynamo.config.patch(self.DYNAMO_OPTIONS):
                    x = torch.compile(forward_backward, fullgraph=True)(y)
        self.assert_exact(flow, x, y)

    @pytest.mark.parametrize("eager", [True, False], ids=["eager", "compiled"])
    def test_gradcheck(self, eager: bool) -> None:
        flow = make_flow()
        solver = FixpointSolver(
            F.linear, event_ndim=(1, 2, 1), maxiter=512, atol=1e-12, rtol=0.0
        )
        fn = solver if eager else torch.compile(solver.__call__)
        x0 = torch.zeros(5, 3, dtype=torch.float64)
        assert torch.autograd.gradcheck(
            lambda weight, bias: fn(x0, weight, bias),
            (flow.weight, flow.bias),
            fast_mode=True,
        )

    def test_nonlinear(self) -> None:
        r"""Check the solution of $x = \cos(x) + c$ and $∂x/∂c = 1/(1 + \sin(x))$."""
        solver = FixpointSolver(lambda x, c: x.cos() + c, atol=1e-12, rtol=0.0)
        c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        x = solver(torch.zeros_like(c), c)
        x.sum().backward()
        assert c.grad is not None
        self.assert_close(x.detach(), 0.7390851332151607, atol=1e-10, rtol=0.0)
        self.assert_close(c.grad, 1 / (1 + x.detach().sin()), atol=1e-10, rtol=0.0)

    def test_modify_solution_in_place(self) -> None:
        r"""Check that the backward pass does not use the modified solution."""
        solver = FixpointSolver(lambda x, c: x.cos() + c, atol=1e-12, rtol=0.0)
        c = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        x = solver(torch.zeros_like(c), c)
        expected = 2 / (1 + x.detach().sin())
        x.mul_(2)
        x.sum().backward()
        assert c.grad is not None
        self.assert_close(c.grad, expected, atol=1e-10, rtol=0.0)

    @pytest.mark.parametrize("dynamic", [None, True], ids=["auto", "dynamic"])
    def test_dynamic_batch_size(self, dynamic: bool | None) -> None:
        r"""Check that a compiled solver supports different batch sizes."""
        flow = make_flow()
        compiled = torch.compile(flow, fullgraph=True, dynamic=dynamic)
        for batch_size in (5, 7, 2):
            y = torch.ones(batch_size, 3, dtype=torch.float64, requires_grad=True)
            flow.zero_grad()
            x = compiled(y)
            x.square().sum().backward()
            self.assert_exact(flow, x, y)

    def test_x0_receives_no_gradient(self) -> None:
        flow = make_flow()
        x0 = make_input()
        flow.solver(x0, make_input()).sum().backward()
        assert x0.grad is None

    def test_no_grad_dependencies(self) -> None:
        solver = FixpointSolver(lambda x: torch.full_like(x, 0.25))
        x = solver(torch.zeros(3))
        self.assert_close(x, 0.25, atol=0.0, rtol=0.0)
        assert not x.requires_grad

    def test_solvers_share_compiled_function(self) -> None:
        r"""Check that a compiled function does not mix up different solvers."""

        @torch.compile(fullgraph=True)
        def solve(solver: FixpointSolver, y: Tensor) -> Tensor:
            return solver(torch.zeros_like(y), y)

        for scale in (1.0, 0.5, 0.25):
            flow = make_flow()
            flow.scale.fill_(scale)
            y = make_input()
            x = solve(flow.solver, y)
            x.square().sum().backward()
            self.assert_exact(flow, x, y, scale=scale)

    def test_buffer_and_parameter_updates(self) -> None:
        r"""Check that compiled code uses the current state of the module."""
        flow = make_flow()
        compiled = torch.compile(flow, fullgraph=True)
        compiled(make_input())
        flow.scale.fill_(0.5)
        with torch.no_grad():
            flow.bias.mul_(3)
        y = make_input()
        x = compiled(y)
        x.square().sum().backward()
        self.assert_exact(flow, x, y, scale=0.5)

    def test_deepcopy(self) -> None:
        r"""Check that the copy solves with its own parameters."""
        flow = make_flow()
        clone = deepcopy(flow)
        with torch.no_grad():
            clone.bias.mul_(3)
        y = make_input()
        x = clone(y)
        x.square().sum().backward()
        self.assert_exact(clone, x, y)
        assert flow.bias.grad is None
        assert flow.state_dict().keys() == {"weight", "bias", "steps", "scale"}

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    def test_solver_is_freed(self, compiled: bool) -> None:
        flow = make_flow()
        fn = torch.compile(flow) if compiled else flow
        fn(make_input()).sum().backward()
        refs = ref(flow), ref(flow.solver)
        del flow, fn
        gc.collect()
        assert [r() for r in refs] == [None, None]

    def test_backward_after_solver_is_deleted(self) -> None:
        r"""Check that the autograd graph keeps the solver alive."""
        flow = make_flow()
        bias, y = flow.bias, make_input()
        x = flow(y)
        del flow
        gc.collect()
        x.sum().backward()
        assert bias.grad is not None

    def test_compiled_backward_after_solver_is_deleted(self) -> None:
        r"""Check that the compiled backward pass does not need the solver."""
        flow = make_flow()
        bias = flow.bias
        x = torch.compile(flow)(make_input())
        del flow
        gc.collect()
        x.sum().backward()
        assert bias.grad is not None

    def test_second_derivative_raises(self) -> None:
        flow = make_flow()
        x = flow(make_input())
        with pytest.raises(NotImplementedError, match="second derivatives"):
            torch.autograd.grad(x.square().sum(), flow.bias, create_graph=True)

    def test_non_contiguous_input(self) -> None:
        flow = make_flow()
        y = torch.arange(15.0, dtype=torch.float64).view(3, 5).mT.requires_grad_()
        x = flow(y)
        x.square().sum().backward()
        self.assert_exact(flow, x, y)

    @pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
    def test_export_outlives_solver(self, strict: bool) -> None:
        flow = make_flow()
        torch.compile(flow)(make_input())  # an earlier trace must not matter.
        expected = flow(make_input()).detach()
        exported = torch.export.export(flow, (make_input(),), strict=strict).module()
        del flow
        gc.collect()
        y = make_input()
        x = exported(y)
        self.assert_close(x.detach(), expected, atol=1e-12, rtol=0.0)
        x.square().sum().backward()
        self.assert_exact(exported, x, y)

    def test_load_export_in_new_process(self, tmp_path: Path) -> None:
        r"""Check that a named solver makes a saved program portable."""
        path = tmp_path / "flow.pt2"
        flow = make_flow(name="test_portable_solver")
        torch.export.save(torch.export.export(flow, (make_input(),)), path)
        torch.save(flow(make_input()).detach(), tmp_path / "expected.pt")
        code = f"""
import torch
from tests.imtskit_special.test_fixpoint_solver import make_flow, make_input
flow = make_flow(name="test_portable_solver")
actual = torch.export.load({str(path)!r}).module()(make_input())
expected = torch.load({str(tmp_path / "expected.pt")!r})
torch.testing.assert_close(actual.detach(), expected)
"""
        root = Path(__file__).parents[2]
        subprocess.run([sys.executable, "-c", code], check=True, cwd=root)

    def test_duplicate_name(self) -> None:
        r"""Check that a name is unique, but can be reused once the solver is freed."""
        solver = FixpointSolver(torch.cos, name="test_duplicate_solver")
        with pytest.raises(ValueError, match="already exists"):
            FixpointSolver(torch.sin, name="test_duplicate_solver")
        del solver
        gc.collect()
        solver = FixpointSolver(lambda x: 0.5 * x + 1, name="test_duplicate_solver")
        self.assert_close(solver(torch.zeros(2)), 2.0, atol=1e-5, rtol=0.0)

    def test_captured_tensor_raises(self) -> None:
        c = torch.ones(2, requires_grad=True)
        solver = FixpointSolver(lambda x: 0.5 * x + c)
        with pytest.raises(TypeError, match="captures tensors"):
            solver(torch.zeros(2))

    def test_shape_mismatch_raises(self) -> None:
        solver = FixpointSolver(lambda x, y: 0.5 * x + y)
        with pytest.raises(UncapturedHigherOrderOpError, match="same metadata"):
            solver(torch.zeros(3), torch.ones(2, 3))

    @pytest.mark.parametrize(
        "options", [{"maxiter": 0}, {"atol": -1.0}, {"rtol": -1.0}]
    )
    def test_invalid_options_raise(self, options: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="must be"):
            FixpointSolver(torch.cos, **options)
