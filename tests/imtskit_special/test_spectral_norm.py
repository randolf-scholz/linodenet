r"""Test the spectral norm implementation."""

import math
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from imtskit_special import spectral_norm, spectral_norm_native
from imtskit_special.compiled import spectral_norm as spectral_norm_cpp
from imtskit_special.fallbacks import spectral_norm as spectral_norm_py
from imtskit_special.fallbacks.singular_triplet import (
    State,
    _body_fn as body_fn,
    _cond_fn as cond_fn,
    _power_iter as spectral_norm_impl,
)
from tests.testing import DEVICES, SEEDS_5, TestSuite, timer
from tests.testing.examples import ExampleWithKnownSVD

from .fixtures import Inputs, Operator, TestOperatorRegistration

_cpp_only = pytest.mark.parametrize(
    "op", [torch.ops.imtskit_special.spectral_norm.default], indirect=True, ids=["cpp"]
)


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture(
        params=[torch.ops.imtskit_special.spectral_norm.default, spectral_norm_py],
        ids=["cpp", "python"],
    )
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param

    def make_inputs(self, device: str) -> Inputs:
        A = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]], device=device)
        return (A.requires_grad_(),), {"u0": A.new_ones(2), "v0": A.new_ones(3)}

    @_cpp_only
    @pytest.mark.parametrize("strict", [True, False])
    @torch.no_grad()
    def test_export_zero_matrix(
        self, model: nn.Module, inputs: Inputs, *, strict: bool
    ) -> None:
        r"""A graph exported with a nonzero matrix must also handle zero."""
        (A,), kwargs = inputs
        exported = torch.export.export(model, (A,), kwargs, strict=strict).module()
        zero = torch.zeros_like(A)
        torch.testing.assert_close(model(zero, **kwargs), A.new_tensor(0.0))
        torch.testing.assert_close(exported(zero, **kwargs), A.new_tensor(0.0))

    @_cpp_only
    @torch.no_grad()
    def test_compiled_zero_matrix(self, model: nn.Module, inputs: Inputs) -> None:
        (A,), kwargs = inputs
        compiled = torch.compile(model, fullgraph=True)
        compiled(A, **kwargs)
        torch.testing.assert_close(
            compiled(torch.zeros_like(A), **kwargs), A.new_tensor(0.0)
        )

    def test_value_and_gradient(self, model: nn.Module, inputs: Inputs) -> None:
        (A,), kwargs = inputs
        sigma = model(A, **kwargs)
        torch.testing.assert_close(sigma, A.new_tensor(5.0))
        sigma.backward(A.new_tensor(2.0))
        torch.testing.assert_close(
            A.grad, A.new_tensor([[1.2, 1.6, 0.0], [0.0, 0.0, 0.0]])
        )


@pytest.mark.filterwarnings("ignore:No convergence")
@pytest.mark.parametrize("impl", [spectral_norm_cpp, spectral_norm_py])
@pytest.mark.parametrize(
    ("maxiter", "iterations"), [(1, 8), (8, 8), (15, 8), (16, 16), (17, 16)]
)
def test_maxiter_counts_iterations(
    impl: Callable[..., Tensor], maxiter: int, iterations: int
) -> None:
    r"""`maxiter` counts power iterations, rounded down to a multiple of 8, but at least 8."""
    A = torch.tensor([[1.0, 0.0], [0.0, 0.99]], dtype=torch.float64)
    x = A.new_ones(2)
    # Starting from v=[1, 1], k iterations yield u ∝ [1, 0.99²ᵏ⁻¹] and v ∝ [1, 0.99²ᵏ].
    u = A.new_tensor([1.0, 0.99 ** (2 * iterations - 1)])
    v = A.new_tensor([1.0, 0.99 ** (2 * iterations)])
    expected = u.dot(A.mv(v)) / (u.norm() * v.norm())
    actual = impl(A, u0=x, v0=x, maxiter=maxiter, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("impl", [spectral_norm_cpp, spectral_norm_py])
@pytest.mark.parametrize("maxiter", [0, -1])
def test_nonpositive_maxiter_raises(impl: Callable[..., Tensor], maxiter: int) -> None:
    r"""Without any iterations, the result would depend on the starting vectors."""
    with pytest.raises((RuntimeError, ValueError), match="maxiter must be a positive"):
        impl(torch.eye(2), maxiter=maxiter)


@pytest.mark.parametrize("impl", [spectral_norm_cpp, spectral_norm_py])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_scale_invariance(impl: Callable[..., Tensor], scale: float) -> None:
    r"""The accuracy must not depend on the magnitude of the input."""
    A = scale * torch.tensor([[3.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    x = A.new_ones(2)
    actual = impl(A, u0=x, v0=x)
    torch.testing.assert_close(actual, A[0, 0], atol=0, rtol=1e-9)


@pytest.mark.parametrize(
    ("A", "error"),
    [
        pytest.param(torch.eye(2) * math.nan, RuntimeError, id="nan"),
        pytest.param(torch.eye(2) * math.inf, RuntimeError, id="inf"),
        pytest.param(torch.diag(torch.tensor([1.0, 0.9999])), None, id="slow"),
        pytest.param(torch.diag(torch.tensor([1e-8, 0.9999e-8])), None, id="slow-tiny"),
        pytest.param(torch.eye(2), None, id="converged"),
        pytest.param(torch.zeros(2, 2), None, id="zero"),
    ],
)
def test_same_errors_and_warnings(A: Tensor, error: type[Exception] | None) -> None:
    r"""The C++ and Python versions must emit identical errors and warnings."""
    x = A.new_ones(2)
    messages = []
    for impl in (spectral_norm_cpp, spectral_norm_py):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            with pytest.raises(error) if error is not None else nullcontext() as exc:
                impl(A, u0=x, v0=x, maxiter=20)
        # C++ warnings additionally mention the source location.
        messages.append((
            None if exc is None else str(exc.value),
            [str(w.message).partition(" (Triggered internally")[0] for w in record],
        ))
    assert messages[0] == messages[1]


class TestPythonFallback:
    r"""Check compilation of the Python power iteration loop."""

    def test_compile_torch_while(self) -> None:
        A = torch.randn(8, 4)
        u = torch.randn(8)
        v = torch.randn(4)
        grad_u = A.mv(v)
        grad_v = A.mT.mv(u)

        maxiter = 10
        atol = 1e-6
        rtol = 1e-6
        budget = torch.as_tensor(maxiter, device=A.device, dtype=torch.int32)
        atol_t = torch.as_tensor(atol, device=A.device, dtype=A.dtype)
        rtol_t = torch.as_tensor(rtol, device=A.device, dtype=A.dtype)

        # test with plain python
        state = State(budget, u, v, grad_u, grad_v, A, atol_t, rtol_t)
        assert cond_fn(state)
        while cond_fn(state):
            state = body_fn(state)
        assert not cond_fn(state)

        # test with torch.compiled cond_fn, body_fn
        compiled_body_fn = torch.compile(body_fn)
        compiled_cond_fn = torch.compile(cond_fn)
        state = State(budget, u, v, grad_u, grad_v, A, atol_t, rtol_t)
        assert compiled_cond_fn(state)
        while compiled_cond_fn(state):
            state = compiled_body_fn(state)
        assert not compiled_cond_fn(state)

        # test with torch.while_loop
        state = State(budget, u, v, grad_u, grad_v, A, atol_t, rtol_t)
        assert cond_fn(state)
        state = torch.while_loop(
            cond_fn=cond_fn,
            body_fn=body_fn,
            carried_inputs=(state,),
        )
        assert not cond_fn(state)

        @torch.compile
        def loop_body(st: State) -> State:
            return torch.while_loop(
                cond_fn=cond_fn,
                body_fn=body_fn,
                carried_inputs=(st,),
            )

        state = State(budget, u, v, grad_u, grad_v, A, atol_t, rtol_t)
        assert cond_fn(state)
        state = loop_body(state)
        assert not cond_fn(state)

        # check forward_impl
        spectral_norm_impl(A, u, v, 10, atol, rtol)
        compiled_impl = torch.compile(spectral_norm_impl)
        compiled_impl(A, u, v, 10, atol, rtol)

        # check the entire spectral norm implementation
        spectral_norm_py(A, maxiter=10)
        compiled_spectral_norm = torch.compile(spectral_norm_py)
        compiled_spectral_norm(A, maxiter=10)


def inner(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute the inner product."""
    return torch.einsum("..., ... ->", x, y)


def compute_spectral_norm_impl(
    impl: Callable[..., Tensor], shape: tuple[int, int], **kwargs: Any
) -> tuple[Tensor, Tensor]:
    r"""Test the spectral norm implementation."""
    m, n = shape
    A0 = torch.randn(m, n)

    # outer gradients
    g_s = torch.randn(())

    # Native Forward
    A_native = nn.Parameter(A0.clone())
    s_native = spectral_norm_native(A_native)

    # Native Backward
    r_native = inner(g_s, s_native)
    r_native.backward()

    # Native Gradient
    assert A_native.grad is not None
    g_native = A_native.grad.clone().detach()

    # Custom Forward
    A_custom = nn.Parameter(A0.clone())
    s_custom = impl(A_custom, **kwargs)

    # Custom Backward
    r_custom = inner(g_s, s_custom)
    r_custom.backward()

    # Custom Gradient
    assert A_custom.grad is not None
    g_custom = A_custom.grad.clone().detach()

    # Compute the errors
    err_value = (s_custom - s_native).norm() / s_native.norm()
    err_grads = (g_custom - g_native).norm() / g_native.norm()

    return err_value, err_grads


SPECTRAL_NORM_IMPLS = {
    "py+compiled": torch.compile(spectral_norm_py),
    "cpp+compile": torch.compile(spectral_norm_cpp),
    "py": spectral_norm_py,
    "cpp": spectral_norm_cpp,
    "native": spectral_norm_native,
}
SHAPES: list[tuple[int, int]] = [
    (1, 1),
    (2, 2),
    (4, 4),
    (16, 16),
    (64, 64),
    (128, 128),
    (16, 64),
    (128, 64),
    (64, 16),
    (64, 128),
    (1, 2),
    (1, 4),
    (1, 16),
    (1, 64),
    (1, 128),
    (2, 1),
    (4, 1),
    (16, 1),
    (64, 1),
    (128, 1),
]


class TestNativeComparison:
    r"""Compare values and gradients with the native PyTorch implementation."""

    SHAPES = [
        # m > n
        (8, 4),
        (32, 16),
        (128, 64),
        (512, 256),
        # m < n
        (4, 8),
        (16, 32),
        (64, 128),
        (256, 512),
        # m == n
        (8, 8),
        (32, 32),
        (128, 128),
        (512, 512),
    ]

    @pytest.mark.skip(reason="Expensive and covered by other tests.")
    @pytest.mark.parametrize("device", DEVICES, ids=str)
    @pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
    def test_spectral_norm(self, device: str, shape: tuple[int, int]) -> None:
        r"""Test the spectral norm implementation."""
        m, n = shape
        A0 = torch.randn(m, n, device=device)
        cond = torch.linalg.cond(A0)

        # Native Forward
        A_native = nn.Parameter(A0.clone())
        with timer() as time:
            s_native = spectral_norm_native(A_native)
        time_val_native = time.elapsed_time

        # Native Backward
        with timer() as time:
            s_native.backward()
        assert A_native.grad is not None
        g_native = A_native.grad.clone().detach()
        time_grad_native = time.elapsed_time

        # Custom Forward
        A_custom = nn.Parameter(A0.clone())
        with timer() as time:
            s_custom = spectral_norm(A_custom)
        time_val_custom = time.elapsed_time

        # Custom Backward
        with timer() as time:
            s_custom.backward()
        assert A_custom.grad is not None
        g_custom = A_custom.grad.clone().detach()
        time_grad_custom = time.elapsed_time

        err_value = torch.norm(s_custom - s_native) / torch.norm(s_native)
        err_grads = torch.norm(g_custom - g_native) / torch.norm(g_native)
        print(f"{shape=}  {device=}  {cond=}")
        print(f"ERRORS: value: {err_value:.4%}, grad: {err_grads:.4%}")
        print(
            f"TIME (native): value: {time_val_native:.4f}, grad: {time_grad_native:.4f}"
        )
        print(
            f"TIME (custom): value: {time_val_custom:.4f}, grad: {time_grad_custom:.4f}"
        )

        assert s_custom > 0, "Singular value is non-positive."
        assert err_value < 1e-4, "Large error in spectral norm value"
        assert err_grads < 1e-2, "Large error in spectral norm gradient"
        assert time_grad_custom < 1.2 * time_grad_native, "Custom backward is too slow"

    @pytest.mark.parametrize("value_tol", [1e-5])
    @pytest.mark.parametrize("grads_tol", [1e-3])
    def test_spectral_norm_grad(self, value_tol: float, grads_tol: float) -> None:
        r"""Test the spectral norm."""
        M, N, NUM_RUNS, SEED = 16, 16, 100, 0
        torch.manual_seed(SEED)
        err_vals = []
        err_grad = []
        for _ in range(NUM_RUNS):
            err_value, err_grads = compute_spectral_norm_impl(spectral_norm, (M, N))
            err_vals.append(err_value.item())
            err_grad.append(err_grads.item())
        avgerr_vals = sum(err_vals) / len(err_vals)
        avgerr_grad = sum(err_grad) / len(err_grad)
        print(f"Average Error:: {avgerr_vals:.3e}, grad: {avgerr_grad:.3e}")
        assert avgerr_vals < value_tol, f"Value error {avgerr_vals:.3e} > {value_tol=}"
        assert avgerr_grad < grads_tol, f"Grad error {avgerr_grad:.3e} > {grads_tol=}"
        print("All tests passed.")


@pytest.mark.parametrize("seed", SEEDS_5, ids="seed={}".format)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", SPECTRAL_NORM_IMPLS)
class TestCorrectness(TestSuite):
    r"""Check each implementation against matrices with known singular values and vectors."""

    SPECTRAL_NORMS = SPECTRAL_NORM_IMPLS
    SHAPES = SHAPES
    ATOL = 1e-3
    RTOL = 1e-5

    def check_forward_pass(
        self,
        case: ExampleWithKnownSVD,
        sigma: Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Check that the spectral norm matches the analytical value."""
        sigma_ref = case.spectral_norm
        assert sigma.isfinite().all()
        assert sigma_ref.isfinite().all()
        assert sigma.shape == sigma_ref.shape
        assert (sigma > 0).all()
        assert (sigma_ref > 0).all()
        self.assert_close(sigma, sigma_ref, atol=atol, rtol=rtol)

    def check_backward_pass(
        self,
        case: ExampleWithKnownSVD,
        sigma: Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Check that the backward pass returns a valid spectral-norm subgradient."""
        A = case.value
        sigma.backward()
        assert A.grad is not None
        assert A.grad.isfinite().all()

        grad = A.grad
        analytical_value = case.spectral_norm
        analytical_grad = case.spectral_norm_gradient
        # For the spectral norm, subgradients admit the dual characterization
        #    ∂‖A‖₂ = {G : ‖G‖_* ≤ 1 and ⟨G, A⟩ = ‖A‖₂},
        # where ‖·‖_* is the nuclear norm dual to ‖·‖₂. This avoids checking the
        # global subgradient inequality against all perturbations X explicitly.
        grad_inner = inner(grad, A)
        self.assert_close(grad_inner, analytical_value, atol=atol, rtol=rtol)
        grad_nuclear_norm = torch.linalg.matrix_norm(grad, ord="nuc")
        self.assert_upper_bounded(grad_nuclear_norm, 1.0, atol=atol, rtol=rtol)

        if case.S.shape[-1] >= 2:
            spectral_gap = case.S[..., 0] - case.S[..., 1]
            if spectral_gap <= atol + rtol * analytical_value.abs():
                return

        self.assert_close(grad, analytical_grad, atol=atol, rtol=rtol)

    def test_rank_one(
        self,
        method: str,
        *,
        shape: tuple[int, int],
        seed: int,
        device: str | torch.device,
    ) -> None:
        r"""Test the accuracy of the gradient for rank one matrices.

        The analytical gradient is ∂‖A‖₂/∂A = uvᵀ, where u and v are the singular vectors.
        In particular, for rank one matrices A=uvᵀ, the gradient is ∂‖A‖₂/∂A = uvᵀ/(‖u‖⋅‖v‖).
        """
        impl = self.SPECTRAL_NORMS[method]
        case = ExampleWithKnownSVD.rank_one(
            shape, dtype=torch.float, device=device, rng=seed
        )
        u0, v0 = case.initial_vectors(seed)
        sigma = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_diagonal(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""Check the spectral norm and its gradient for signed diagonal matrices."""
        impl = self.SPECTRAL_NORMS[method]
        case = ExampleWithKnownSVD.diagonal(shape, dtype=torch.float, device=device)
        u0, v0 = case.initial_vectors(seed)
        sigma = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_quasi_gaussian(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""We test the analytical result for random matrices.

        We randomly sample U, S and V.
        """
        impl = self.SPECTRAL_NORMS[method]
        case = ExampleWithKnownSVD.quasi_gaussian(
            shape, dtype=torch.float, device=device, rng=seed
        )
        u0, v0 = case.initial_vectors(seed)
        sigma = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_repeated_singular_values(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""Tests algorithm against an orthogonal matrix.

        Note:
            For repeated singular values, the gradient is no longer unique.
            We therefore only test that the returned gradient is a valid
            subgradient of the spectral norm.
        """
        impl = self.SPECTRAL_NORMS[method]
        case = ExampleWithKnownSVD.repeated_singular_values(
            shape, dtype=torch.float, device=device, rng=seed
        )
        sigma = impl(case.value)
        self.check_forward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
