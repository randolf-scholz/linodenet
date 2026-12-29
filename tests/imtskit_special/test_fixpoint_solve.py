import math
import warnings
from collections.abc import Callable
from enum import StrEnum
from typing import Concatenate, NamedTuple

import pytest
import torch
from pytest_xfail import xfail
from torch import Tensor, nn
from torch._dynamo.exc import Unsupported
from torch.nn import functional as F

from imtskit_special.fallbacks import fixpoint_solve
from imtskit_special.fallbacks.fixpoint_solver import (
    FixpointSolution,
    FixpointSolver,
    _iterate,
    _iterate_python,
)
from tests.testing import TestSuite

from .fixtures import SOLVER_BACKENDS, Inputs, Operator, TestOperatorRegistration


def _solve_linear(x0: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    r"""Keep the callable static and expose the differentiable parameters to export."""
    return fixpoint_solve(F.linear, x0, args=(weight, bias))


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture
    def backend(self, device: str) -> str:
        return SOLVER_BACKENDS[device]

    @pytest.fixture
    def op(self) -> Operator:
        return _solve_linear

    def make_inputs(self, device: str) -> Inputs:
        x0 = torch.zeros(2, 2, device=device)
        weight = x0.new_tensor([[0.5, 0.125], [0.0, 0.25]], requires_grad=True)
        bias = x0.new_tensor([1.0, -0.5], requires_grad=True)
        return (x0, weight, bias), {}

    @xfail(raises=Unsupported, reason="The backward solve runs in a Python loop.")
    def test_compiled_backward(
        self, model: nn.Module, inputs: Inputs, backend: str
    ) -> None:
        super().test_compiled_backward(model, inputs, backend)

    @pytest.mark.parametrize("strict", [True, False])
    @xfail(
        raises=(Unsupported, AssertionError),
        reason="`torch.export` drops the hook, or fails on its Python loop if strict.",
    )
    def test_export_backward(
        self, model: nn.Module, inputs: Inputs, *, strict: bool
    ) -> None:
        super().test_export_backward(model, inputs, strict=strict)


class ShiftedHalfMap(nn.Module):
    r"""Simple affine contraction $f(x) = ½x + b$ with learnable bias."""

    def __init__(self, bias: Tensor, /) -> None:
        super().__init__()
        self.bias = nn.Parameter(bias)

    def forward(self, x: Tensor, /) -> Tensor:
        return 0.5 * x + self.bias


class LinearModule(nn.Module):
    r"""Linear contraction $f(x) = xAᵀ + b$ with trainable weight and bias."""

    def __init__(self, weight: Tensor, bias: Tensor, /) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

    def forward(self, x: Tensor, /) -> Tensor:
        return F.linear(x, self.weight, self.bias)


class Case(NamedTuple):
    fn: Callable[Concatenate[Tensor, ...], Tensor]
    x: Tensor
    args: tuple[Tensor, ...]


class Mode(StrEnum):
    EAGER = "eager"
    COMPILE_FORWARD = "compile-forward"
    COMPILE_BACKWARD = "compile-backward"


class TestFixpoint(TestSuite):
    VALUE_ATOL = 1e-6
    VALUE_RTOL = 1e-6
    # `trace_autograd_ops` lets Dynamo trace `loss.backward()`, so forward and
    # backward compile into one graph. `fullgraph` turns a graph break, which would
    # silently run the backward eagerly, into a failure.
    DYNAMO_OPTIONS = {
        "trace_autograd_ops": True,
        "compiled_autograd": False,
    }

    def run_check(self, mode: Mode, solver, case: Case, /) -> Tensor:
        r"""Run the solver and backpropagate a loss, returning the solution."""

        def forward(y0: Tensor) -> tuple[Tensor, Tensor]:
            y = solver(case.fn, y0, *case.args)
            return y, y.square().sum()

        def backward(y0: Tensor) -> Tensor:
            y, error = forward(y0)
            error.backward()
            return y.detach()

        match mode:
            case Mode.EAGER:
                y_star = backward(case.x)
            case Mode.COMPILE_FORWARD:
                y_star, loss = torch.compile(forward)(case.x)
                loss.backward()
            case Mode.COMPILE_BACKWARD:
                with torch._dynamo.config.patch(self.DYNAMO_OPTIONS):
                    y_star = torch.compile(backward, fullgraph=True)(case.x)

        self.assert_test_case_grads(case)
        return y_star.detach()

    def assert_test_case_grads(self, case: Case, /) -> None:
        if case.args:
            assert case.args[0].grad is not None
            assert case.args[1].grad is not None
            return

        assert isinstance(case.fn, nn.Module)
        for parameter in case.fn.parameters():
            assert parameter.grad is not None

    def make_linear_functional(
        self,
        batch_size: int,
        input_size: int,
        /,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Case:
        y = torch.randn(batch_size, input_size, device=device, dtype=dtype)
        weight = torch.randn(input_size, input_size, device=device, dtype=dtype)
        weight = 0.95 * weight / torch.linalg.matrix_norm(weight, ord=2)
        weight = nn.Parameter(weight)
        bias = nn.Parameter(torch.randn(input_size, device=device, dtype=dtype))
        return Case(F.linear, y, (weight, bias))

    def make_linear_module(
        self,
        batch_size: int,
        input_size: int,
        /,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Case:
        case = self.make_linear_functional(
            batch_size,
            input_size,
            device=device,
            dtype=dtype,
        )
        weight, bias = case.args
        module = LinearModule(weight.detach().clone(), bias.detach().clone())
        return Case(module, case.x, ())


class TestFixpointSolve(TestFixpoint):
    SEED = 0

    @pytest.mark.parametrize("mode", list(Mode), ids=str)
    @pytest.mark.parametrize("module", [False, True], ids=["functional", "module"])
    def test_linear(self, mode: Mode, module: bool) -> None:
        case = (
            self.make_linear_module(5, 3)
            if module
            else self.make_linear_functional(5, 3)
        )

        def solver(fn, x, /, *args):
            return fixpoint_solve(
                fn,
                x,
                args=args,
                maxiter=128,
                atol=1e-6,
                rtol=1e-6,
            )

        with xfail(
            mode == Mode.COMPILE_BACKWARD,
            raises=Unsupported,
            reason="The backward solve runs in a Python loop.",
        ):
            self.run_check(mode, solver, case)

    @pytest.mark.parametrize("eager", [True, False], ids=["eager", "compiled"])
    @pytest.mark.parametrize("module", [False, True], ids=["functional", "module"])
    def test_gradcheck(self, eager: bool, module: bool) -> None:
        r"""Check `fixpoint_solve` gradients for a linear map."""
        torch.manual_seed(self.SEED)
        case = (
            self.make_linear_module(5, 3, dtype=torch.float64)
            if module
            else self.make_linear_functional(5, 3, dtype=torch.float64)
        )
        x = case.x.detach().requires_grad_()
        args = tuple(arg.detach().requires_grad_() for arg in case.args)

        def func(y: Tensor, /, *parameters: Tensor) -> Tensor:
            return fixpoint_solve(
                case.fn,
                y,
                args=parameters,
                maxiter=128,
                atol=1e-10,
                rtol=1e-10,
            )

        impl = func if eager else torch.compile(func)

        passed = torch.autograd.gradcheck(
            impl,
            (x, *args),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-6,
            fast_mode=True,
        )
        assert passed

    @pytest.mark.parametrize("module", [False, True], ids=["functional", "module"])
    def test_linear_closed_form(self, module: bool) -> None:
        r"""Check `fixpoint_solve` against the exact linear fixed point."""
        torch.manual_seed(self.SEED)
        case = (
            self.make_linear_module(5, 3, dtype=torch.float64)
            if module
            else self.make_linear_functional(5, 3, dtype=torch.float64)
        )
        x = case.x.detach().requires_grad_()
        x_star = fixpoint_solve(
            case.fn,
            x,
            args=case.args,
            maxiter=128,
            atol=1e-10,
            rtol=1e-10,
        )
        loss = x_star.square().sum()
        loss.backward()

        if module:
            assert isinstance(case.fn, LinearModule)
            weight = case.fn.weight
            bias = case.fn.bias
        else:
            weight, bias = case.args

        assert weight.grad is not None
        assert bias.grad is not None
        assert x.grad is None

        reference_weight = weight.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()
        eye = torch.eye(reference_weight.shape[-1], dtype=x.dtype, device=x.device)
        reference_x = torch.linalg.solve(eye - reference_weight, reference_bias)
        reference_x = reference_x.expand_as(x_star)
        reference_loss = reference_x.square().sum()
        reference_loss.backward()

        assert reference_weight.grad is not None
        assert reference_bias.grad is not None
        self.assert_close(x_star, reference_x.detach(), atol=1e-10, rtol=1e-10)
        self.assert_close(weight.grad, reference_weight.grad, atol=1e-9, rtol=1e-9)
        self.assert_close(bias.grad, reference_bias.grad, atol=1e-9, rtol=1e-9)

    def test_fixpoint_solve_module_parameter_gradient(self) -> None:
        r"""Check that module parameters used via `fn` receive gradients."""
        module = ShiftedHalfMap(torch.tensor([0.1, -0.2], dtype=torch.float64))
        x0 = torch.zeros(2, dtype=torch.float64)

        x_star = fixpoint_solve(module, x0, maxiter=128, atol=1e-12, rtol=0.0)
        loss = x_star.square().sum()
        loss.backward()

        grad_expected = 8.0 * module.bias.detach()

        assert module.bias.grad is not None
        self.assert_close(
            module.bias.grad,
            grad_expected,
            atol=1e-10,
            rtol=1e-10,
        )

    def test_fixpoint_solve_constant_map_without_grad_dependencies(self) -> None:
        r"""Check a constant map fixed point with no differentiable dependencies."""

        def fn(x: Tensor, /) -> Tensor:
            return torch.full_like(x, 0.25)

        x0 = torch.zeros(3, dtype=torch.float64)
        x_star = fixpoint_solve(fn, x0, maxiter=32, atol=1e-12, rtol=0.0)

        self.assert_close(
            x_star,
            torch.full_like(x0, 0.25),
            atol=1e-12,
            rtol=0.0,
        )
        assert not x_star.requires_grad

    def test_cosine_forward_and_backward(self) -> None:
        r"""Check value and gradient for the fixed point near $x = \cos(x)$."""

        def fn(z: Tensor, c: Tensor) -> Tensor:
            return torch.cos(z) + c

        shift = torch.zeros((), requires_grad=True)
        x0 = torch.zeros((), dtype=torch.float64)
        x = fixpoint_solve(fn, x0, args=(shift,), maxiter=128, atol=1e-10, rtol=0.0)
        loss = x.square()
        loss.backward()

        expected_x = torch.tensor(0.7390851332151607)
        expected_grad = 2 * expected_x.item() / (1 + math.sin(expected_x.item()))

        self.assert_close(x, expected_x, atol=self.VALUE_ATOL, rtol=self.VALUE_RTOL)
        assert shift.grad is not None
        self.assert_close(
            shift.grad,
            torch.tensor(expected_grad),
            atol=self.VALUE_ATOL,
            rtol=self.VALUE_RTOL,
        )

    def test_second_derivative_raises(self) -> None:
        z = torch.ones(3, dtype=torch.float64, requires_grad=True)
        x_star = fixpoint_solve(lambda x: 0.5 * x.cos() + z, torch.zeros_like(z))
        with pytest.raises(NotImplementedError, match="second derivatives"):
            torch.autograd.grad(x_star.square().sum(), z, create_graph=True)

    def test_interacting_samples(self) -> None:
        r"""Check an operator that `FixpointSolver` does not support.

        The map $f(x) = ½(x - \bar{x}) + z$ mixes samples and captures $z$. Its fixed
        point is $x = 2z - \bar{z}$.
        """
        z = torch.arange(6.0, dtype=torch.float64).view(3, 2).requires_grad_()
        x_star = fixpoint_solve(
            lambda x: 0.5 * (x - x.mean(0)) + z,
            torch.zeros_like(z),
            atol=1e-12,
            rtol=0.0,
        )
        self.assert_close(x_star, 2 * z - z.mean(0), atol=1e-10, rtol=0.0)
        (actual,) = torch.autograd.grad(x_star.square().sum(), z)
        (expected,) = torch.autograd.grad((2 * z - z.mean(0)).square().sum(), z)
        self.assert_close(actual, expected, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("iterate", [_iterate, _iterate_python])
@pytest.mark.parametrize("value", [torch.nan, torch.inf])
def test_non_finite_elements(
    iterate: Callable[..., FixpointSolution], value: float
) -> None:
    r"""Check that non-finite elements stop early, but only after the others converged."""
    bias = torch.tensor([1.0, value], dtype=torch.float64)
    solution = iterate(
        lambda x: 0.5 * x + bias,
        torch.zeros_like(bias),
        maxiter=torch.tensor(256),
        atol=torch.tensor(1e-3, dtype=torch.float64),
        rtol=torch.tensor(0.0, dtype=torch.float64),
    )
    x_star = solution.x
    assert not x_star[1].isfinite()
    assert not solution.converged
    # The first element halves its distance to 2 in each step, so the error shows when the
    # iteration stopped.
    assert 1e-5 < (x_star[0] - 2).abs() < 1e-3
    assert solution.steps < 20
    with pytest.warns(RuntimeWarning, match="1 elements are not finite"):
        solution.diagnose("solve")


@pytest.mark.parametrize("solver", ["fixpoint_solve", "FixpointSolver"])
def test_convergence_warnings(solver: str) -> None:
    r"""Check that both solves warn if they run out of iterations, but only then."""

    def solve(z: Tensor, maxiter: int) -> Tensor:
        fn = lambda x, z: 0.5 * x + z
        x0 = torch.zeros_like(z)
        if solver == "FixpointSolver":
            return FixpointSolver(fn, maxiter=maxiter)(x0, z)
        return fixpoint_solve(fn, x0, args=(z,), maxiter=maxiter)

    z = torch.ones(3, requires_grad=True)
    with pytest.warns(RuntimeWarning, match="forward solve did not converge after 4"):
        x_star = solve(z, maxiter=4)
    with pytest.warns(RuntimeWarning, match="backward solve did not converge after 4"):
        x_star.sum().backward()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solve(z, maxiter=256).sum().backward()
