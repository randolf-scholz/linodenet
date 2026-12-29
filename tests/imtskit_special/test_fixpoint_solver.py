import gc
from copy import deepcopy
from enum import StrEnum
from typing import Any
from uuid import uuid4
from weakref import ref

import pytest
import torch
from pytest_xfail import xfail
from torch import Tensor, nn
from torch._dynamo.compiled_autograd import _enable as enable_compiled_autograd
from torch._dynamo.exc import UncapturedHigherOrderOpError
from torch.nn import functional as F

from imtskit_special.fallbacks._export import _register
from imtskit_special.fallbacks.fixpoint_solver import FixpointSolver, _solve_meta
from tests.testing import DEVICES, TestSuite

from .fixtures import Inputs, Operator, TestOperatorRegistration


class Mode(StrEnum):
    EAGER = "eager"
    COMPILE_FORWARD = "compile-forward"
    COMPILE_BACKWARD = "compile-backward"


class AffineFlow(nn.Module):
    r"""Owns a solver for $x = xAᵀ + b + z$ that is bound to its own method."""

    steps: Tensor
    scale: Tensor

    def __init__(self, weight: Tensor, bias: Tensor, /) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)
        self.register_buffer("steps", torch.tensor(1))  # not differentiable
        self.register_buffer("scale", torch.ones_like(bias))
        self.solver = FixpointSolver(self.step, maxiter=512, atol=1e-12, rtol=0.0)

    def step(self, x: Tensor, z: Tensor, /) -> Tensor:
        return self.scale * F.linear(x, self.weight, self.bias) + self.steps * z

    # Note: Strict export does not support positional-only arguments.
    def forward(self, z: Tensor) -> Tensor:
        return self.solver(torch.zeros_like(z), z)


def make_flow(*, device: str = "cpu") -> AffineFlow:
    torch.manual_seed(0)
    weight = torch.randn(3, 3, device=device, dtype=torch.float64)
    weight *= 0.9 / torch.linalg.matrix_norm(weight, ord=2)
    bias = torch.randn(3, device=device, dtype=torch.float64)
    return AffineFlow(weight, bias).to(device)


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

    def test_opcheck(self, op: Operator, inputs: Inputs) -> None:
        r"""Check the operator that represents the solver in exported programs."""
        if isinstance(op, AffineFlow):
            # Same call as in `AffineFlow.forward`.
            solver = op.solver
            [z], _ = inputs
            x0 = torch.zeros_like(z)
            args = (z,)
        else:
            assert isinstance(op, FixpointSolver)
            solver = op
            [x0, *args], _ = inputs

        options = (torch.tensor(512), x0.new_tensor(1e-6), x0.new_tensor(1e-6))
        op_inputs = (x0, *options, *solver.op.params.values(), *args)

        # PyTorch caches the schema by name, so a name must not be used twice.
        solve = _register(
            solver._solver_autograd_fn,  # noqa: SLF001
            _solve_meta,
            name=f"test_opcheck_{uuid4().hex}",
            num_inputs=len(op_inputs),
        )
        torch.library.opcheck(solve, op_inputs)

    def test_compiled_backward(self, model: nn.Module, inputs: Inputs) -> None:
        r"""Like the base test, but the last combination fails due to a PyTorch bug."""
        expected = self._backward(model, inputs)
        compiled = torch.compile(model, fullgraph=True)
        torch.testing.assert_close(self._backward(compiled, inputs), expected)
        with enable_compiled_autograd(torch.compile(fullgraph=True)):
            torch.testing.assert_close(self._backward(model, inputs), expected)
            # Compiled autograd cannot trace a `torch.while_loop` in the backward graph of
            # a compiled model, since PyTorch generates the code of its body lazily.
            #
            # There is a workaround, tested with PyTorch 2.16:
            # 1. Compile with `torch._dynamo.config.use_lazy_graph_module = False`.
            # 2. Start the backward solve from `torch.zeros_like(grad)` instead of `grad`.
            # 3. Stack `atol` and `rtol` into one tensor.
            #
            # Steps 2 and 3 are needed since `torch.while_loop` rejects getting the same
            # tensor twice, but Inductor removes clones and merges equal constants.
            #
            # We do not use it, since it makes the solver harder to understand, only helps
            # with a private option, and can still fail if the batch size changes.
            with xfail(
                True,
                raises=UncapturedHigherOrderOpError,
                match="_lazy_forward",
                reason="Compiled autograd cannot trace lazy graph modules.",
            ):
                torch.testing.assert_close(self._backward(compiled, inputs), expected)


class TestFixpointSolver(TestSuite):
    # Trace `loss.backward()`, so that forward and backward compile into one graph.
    DYNAMO_OPTIONS = {"trace_autograd_ops": True, "compiled_autograd": False}

    def assert_exact(
        self, flow: Any, x: Tensor, z: Tensor, /, *, scale: float = 1.0
    ) -> None:
        r"""Compare with $x = (s⋅b + z)(𝕀 - s⋅A)⁻ᵀ$ and the gradients of $‖x‖²$."""
        weight, bias, z_ref = (
            t.detach().clone().requires_grad_() for t in (flow.weight, flow.bias, z)
        )
        eye = torch.eye(3, dtype=z.dtype, device=z.device)
        x_ref = torch.linalg.solve(eye - scale * weight, (z_ref + scale * bias).mT).mT
        x_ref.square().sum().backward()
        self.assert_close(x.detach(), x_ref.detach(), atol=1e-9, rtol=1e-9)
        for actual, expected in [(flow.weight, weight), (flow.bias, bias), (z, z_ref)]:
            assert actual.grad is not None
            assert expected.grad is not None
            self.assert_close(actual.grad, expected.grad, atol=1e-8, rtol=1e-8)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("mode", list(Mode), ids=str)
    def test_closed_form(self, mode: Mode, device: str) -> None:
        flow = make_flow(device=device)
        z = make_input(device=device)

        def forward_backward(z: Tensor) -> Tensor:
            x = flow(z)
            x.square().sum().backward()
            return x.detach()

        match mode:
            case Mode.EAGER:
                x = forward_backward(z)
            case Mode.COMPILE_FORWARD:
                x = torch.compile(flow, fullgraph=True)(z)
                x.square().sum().backward()
            case Mode.COMPILE_BACKWARD:
                with torch._dynamo.config.patch(self.DYNAMO_OPTIONS):
                    x = torch.compile(forward_backward, fullgraph=True)(z)
        self.assert_exact(flow, x, z)

    @pytest.mark.parametrize("eager", [True, False], ids=["eager", "compiled"])
    def test_gradcheck(self, eager: bool) -> None:
        flow = make_flow()
        solver = FixpointSolver(
            F.linear, event_ndim=(1, 2, 1), maxiter=512, atol=1e-12, rtol=0.0
        )
        fn = solver if eager else torch.compile(solver.__call__)
        x0 = torch.zeros(5, 3, dtype=torch.float64)
        passes = torch.autograd.gradcheck(
            lambda weight, bias: fn(x0, weight, bias),
            (flow.weight, flow.bias),
            fast_mode=True,
        )
        assert passes

    def test_nonlinear(self) -> None:
        r"""Check the solution of $x = \cos(x) + z$ and $∂x/∂z = 1/(1 + \sin(x))$."""
        solver = FixpointSolver(lambda x, z: x.cos() + z, atol=1e-12, rtol=0.0)
        z = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        x = solver(torch.zeros_like(z), z)
        x.sum().backward()
        assert z.grad is not None
        self.assert_close(x.detach(), 0.7390851332151607, atol=1e-10, rtol=0.0)
        self.assert_close(z.grad, 1 / (1 + x.detach().sin()), atol=1e-10, rtol=0.0)

    @pytest.mark.parametrize("name", ["weight", "bias", "scale", "solution"])
    def test_in_place_change_raises(self, name: str) -> None:
        r"""Check that changing a saved tensor does not yield wrong gradients."""
        flow = make_flow()
        x = flow(make_input())
        loss = x.sum()
        with torch.no_grad():
            (x if name == "solution" else getattr(flow, name)).mul_(0.5)
        with pytest.raises(RuntimeError, match="inplace operation"):
            loss.backward()

    @pytest.mark.parametrize("dynamic", [None, True], ids=["auto", "dynamic"])
    def test_dynamic_batch_size(self, dynamic: bool | None) -> None:
        r"""Check that a compiled solver supports different batch sizes."""
        flow = make_flow()
        compiled = torch.compile(flow, fullgraph=True, dynamic=dynamic)
        for batch_size in (5, 7, 2):
            z = torch.ones(batch_size, 3, dtype=torch.float64, requires_grad=True)
            flow.zero_grad()
            x = compiled(z)
            x.square().sum().backward()
            self.assert_exact(flow, x, z)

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
        def solve(solver: FixpointSolver, z: Tensor) -> Tensor:
            return solver(torch.zeros_like(z), z)

        for scale in (1.0, 0.5, 0.25):
            flow = make_flow()
            flow.scale.fill_(scale)
            z = make_input()
            x = solve(flow.solver, z)
            x.square().sum().backward()
            self.assert_exact(flow, x, z, scale=scale)

    @pytest.mark.parametrize("closure", [False, True], ids=["argument", "closure"])
    def test_compiled_module_op(self, closure: bool) -> None:
        r"""Check the parameter gradients if `op` is a module instead of a method."""

        class Step(nn.Module):
            def __init__(self, flow: AffineFlow, /) -> None:
                super().__init__()
                self.flow = flow

            def forward(self, x: Tensor, z: Tensor, /) -> Tensor:
                return self.flow.step(x, z)

        flow = make_flow()
        solver = FixpointSolver(Step(flow), maxiter=512, atol=1e-12, rtol=0.0)
        z = make_input()
        x = (
            torch.compile(lambda z: solver(torch.zeros_like(z), z), fullgraph=True)(z)
            if closure
            else torch.compile(solver.__call__, fullgraph=True)(torch.zeros_like(z), z)
        )
        x.square().sum().backward()
        self.assert_exact(flow, x, z)

    def test_buffer_and_parameter_updates(self) -> None:
        r"""Check that compiled code uses the current state of the module."""
        flow = make_flow()
        compiled = torch.compile(flow, fullgraph=True)
        compiled(make_input())
        flow.scale.fill_(0.5)
        with torch.no_grad():
            flow.bias.mul_(3)
        z = make_input()
        x = compiled(z)
        x.square().sum().backward()
        self.assert_exact(flow, x, z, scale=0.5)

    def test_deepcopy(self) -> None:
        r"""Check that the copy solves with its own parameters."""
        flow = make_flow()
        clone = deepcopy(flow)
        with torch.no_grad():
            clone.bias.mul_(3)
        z = make_input()
        x = clone(z)
        x.square().sum().backward()
        self.assert_exact(clone, x, z)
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
        bias, z = flow.bias, make_input()
        x = flow(z)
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
        z = torch.arange(15.0, dtype=torch.float64).view(3, 5).mT.requires_grad_()
        x = flow(z)
        x.square().sum().backward()
        self.assert_exact(flow, x, z)

    @pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
    def test_export_outlives_solver(self, strict: bool) -> None:
        flow = make_flow()
        torch.compile(flow)(make_input())  # an earlier trace must not matter.
        program = torch.export.export(flow, (make_input(),), strict=strict)
        exported: Any = program.module()
        del flow
        gc.collect()
        z = make_input()
        x = exported(z)
        x.square().sum().backward()
        self.assert_exact(exported, x, z)

    @pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
    def test_export_owns_parameters(self, strict: bool) -> None:
        r"""Check that an exported program uses its own parameters and buffers."""
        flow = make_flow()
        program = torch.export.export(flow, (make_input(),), strict=strict)
        exported: Any = program.module()
        exported.load_state_dict(
            {k: v.clone() for k, v in flow.state_dict().items()}, assign=True
        )
        with torch.no_grad():
            exported.bias.mul_(3)
            exported.scale.fill_(0.5)
        z = make_input()
        x = exported(z)
        x.square().sum().backward()
        self.assert_exact(exported, x, z, scale=0.5)
        assert flow.bias.grad is None

    def test_export_several_solvers(self) -> None:
        r"""Check that exported solvers do not replace each other."""
        flows = [make_flow() for _ in range(3)]
        for flow, scale in zip(flows, (1.0, 0.5, 0.25), strict=True):
            flow.scale.fill_(scale)
        exported = [torch.export.export(f, (make_input(),)).module() for f in flows]
        for flow, scale in zip(exported, (1.0, 0.5, 0.25), strict=True):
            z = make_input()
            x = flow(z)
            x.square().sum().backward()
            self.assert_exact(flow, x, z, scale=scale)

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    def test_shared_submodule(self, compiled: bool) -> None:
        r"""Check that a module keeps its tensors if a submodule is registered twice."""

        class Step(nn.Module):
            def __init__(self, flow: AffineFlow, /) -> None:
                super().__init__()
                self.flow = flow
                self.again = nn.ModuleList([flow])

            def forward(self, x: Tensor, z: Tensor, /) -> Tensor:
                return self.flow.step(x, z)

        flow = make_flow()
        solver = FixpointSolver(Step(flow), maxiter=512, atol=1e-12, rtol=0.0)
        fn = torch.compile(solver.__call__, fullgraph=True) if compiled else solver
        state = dict(flow.named_parameters()) | dict(flow.named_buffers())
        z = make_input()
        x = fn(torch.zeros_like(z), z)
        x.square().sum().backward()
        assert all(getattr(flow, name) is t for name, t in state.items())
        self.assert_exact(flow, x, z)

    def test_captured_tensor_raises(self) -> None:
        c = torch.ones(2, requires_grad=True)
        solver = FixpointSolver(lambda x: 0.5 * x + c)
        with pytest.raises(TypeError, match="captures tensors"):
            solver(torch.zeros(2))

    def test_shape_mismatch_raises(self) -> None:
        solver = FixpointSolver(lambda x, z: 0.5 * x + z)
        with pytest.raises(UncapturedHigherOrderOpError, match="same metadata"):
            solver(torch.zeros(3), torch.ones(2, 3))

    @pytest.mark.parametrize(
        "options", [{"maxiter": 0}, {"atol": -1.0}, {"rtol": -1.0}]
    )
    def test_invalid_options_raise(self, options: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="must be"):
            FixpointSolver(torch.cos, **options)
