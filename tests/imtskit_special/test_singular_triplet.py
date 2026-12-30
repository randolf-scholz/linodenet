import math
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from typing import Any

import numpy as np
import pytest
import scipy
import torch
from numpy.random import default_rng
from torch import Tensor, nn

import imtskit_special
from imtskit_special import singular_triplet, singular_triplet_native
from imtskit_special.compiled import (
    singular_triplet as singular_triplet_cpp,
    spectral_norm as spectral_norm_cpp,
)
from imtskit_special.fallbacks import (
    singular_triplet as singular_triplet_py,
    spectral_norm as spectral_norm_py,
)
from tests.testing import DEVICES, SEEDS_5, TestSuite, timer
from tests.testing.examples import ExampleWithKnownSVD

from .fixtures import Inputs, Operator, TestOperatorRegistration

_cpp_only = pytest.mark.parametrize(
    "op",
    [torch.ops.imtskit_special.singular_triplet.default],
    indirect=True,
    ids=["cpp"],
)


class TestRegistration(TestOperatorRegistration):
    selected: str = "σuv"

    @pytest.fixture(
        params=[
            torch.ops.imtskit_special.singular_triplet.default,
            singular_triplet_py,
        ],
        ids=["cpp", "python"],
    )
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param

    def make_inputs(self, device: str) -> Inputs:
        A = torch.tensor([[5.0, 0.0, 0.0], [0.0, 2.0, 0.0]], device=device)
        return (A.requires_grad_(),), {
            "u0": A.new_tensor([1.0, 0.0]),
            "v0": A.new_tensor([1.0, 0.0, 0.0]),
        }

    @_cpp_only
    @pytest.mark.parametrize("strict", [True, False])
    @torch.no_grad()
    def test_export_zero_matrix(
        self, model: nn.Module, inputs: Inputs, *, strict: bool
    ) -> None:
        r"""A graph exported with a nonzero matrix must also handle zero."""
        (A,), kwargs = inputs
        exported = torch.export.export(model, (A,), kwargs, strict=strict).module()
        torch.testing.assert_close(
            exported(torch.zeros_like(A), **kwargs),
            (A.new_tensor(0.0), kwargs["u0"], kwargs["v0"]),
        )

    @_cpp_only
    @torch.no_grad()
    def test_compiled_zero_matrix(self, model: nn.Module, inputs: Inputs) -> None:
        (A,), kwargs = inputs
        compiled = torch.compile(model, fullgraph=True)
        compiled(A, **kwargs)
        torch.testing.assert_close(
            compiled(torch.zeros_like(A), **kwargs),
            (A.new_tensor(0.0), kwargs["u0"], kwargs["v0"]),
        )

    @pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
    @pytest.mark.parametrize("transpose", [False, True])
    def test_gradcheck(
        self, impl: Callable[..., Any], device: str, *, transpose: bool
    ) -> None:
        r"""Check all three Jacobians away from repeated singular values."""
        A = torch.tensor(
            [[3.0, 4.0, 1.0], [1.0, -1.0, 2.0]], dtype=torch.float64, device=device
        )
        A = (A.mT if transpose else A).contiguous().requires_grad_()
        m, n = A.shape
        fn = partial(impl, u0=A.new_ones(m), v0=A.new_ones(n), atol=1e-12, rtol=1e-12)
        torch.autograd.gradcheck(fn, (A,), nondet_tol=1e-12)

    @pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
    @pytest.mark.parametrize("scale", [1e-30, 1e30])
    def test_backward_extreme_scale(
        self, impl: Callable[..., Any], device: str, scale: float
    ) -> None:
        r"""The VJP must not overflow or underflow, even if σ² does."""
        A = torch.tensor([[5.0, 0.0, 0.0], [0.0, 2.0, 0.0]], device=device)
        A = (scale * A).requires_grad_()
        # Start at the solution, so that the result is exact up to rounding errors.
        u0, v0 = A.new_tensor([1.0, 0.0]), A.new_tensor([1.0, 0.0, 0.0])
        _, u, v = impl(A, u0=u0, v0=v0)
        # The derivatives of u and v are inversely proportional to the scale of A.
        g_u, g_v = A.new_tensor([1.0, 21.0]), A.new_tensor([1.0, 42.0, 5.0])
        (grad,) = torch.autograd.grad((u, v), A, (g_u, g_v))
        expected = A.new_tensor([[0.0, 12.0, 1.0], [9.0, 0.0, 0.0]])
        torch.testing.assert_close(scale * grad, expected)

    @pytest.fixture(params=["σ", "u", "v", "σuv"], ids=["sigma", "u", "v", "all"])
    def selected_outputs(self, request: pytest.FixtureRequest) -> None:
        self.selected = request.param

    def grad_outputs(self, outputs: tuple[Tensor, ...]) -> tuple[Tensor | None, ...]:
        sigma, u, v = outputs
        return (
            sigma.new_tensor(2.0) if "σ" in self.selected else None,
            u.new_tensor([1.0, 21.0]) if "u" in self.selected else None,
            v.new_tensor([1.0, 42.0, 5.0]) if "v" in self.selected else None,
        )

    @pytest.mark.usefixtures("selected_outputs")
    def test_compiled_backward(
        self, model: nn.Module, inputs: Inputs, backend: str
    ) -> None:
        r"""Check individual and joint VJPs for singular values 5 and 2.

        For a perturbation H, du₂ = (5H₂₁ + 2H₁₂)/21,
        dv₂ = (2H₂₁ + 5H₁₂)/21 and dv₃ = H₁₃/5.
        """
        super().test_compiled_backward(model, inputs, backend)
        (A,), _ = inputs
        expected = torch.zeros_like(A)
        if "σ" in self.selected:
            expected[0, 0] = 2
        if "u" in self.selected:
            expected += A.new_tensor([[0.0, 2.0, 0.0], [5.0, 0.0, 0.0]])
        if "v" in self.selected:
            expected += A.new_tensor([[0.0, 10.0, 1.0], [4.0, 0.0, 0.0]])
        torch.testing.assert_close(A.grad, expected)

    @pytest.mark.parametrize("zero_vectors", [True, False])
    def test_zero_matrix_backward(self, inputs: Inputs, *, zero_vectors: bool) -> None:
        r"""At zero, only the σ subgradient contributes, even with explicit vector gradients."""
        (A,), kwargs = inputs
        u, v = kwargs["u0"], kwargs["v0"]
        torch.testing.assert_close(
            singular_triplet_cpp(A, **kwargs), (A.new_tensor(5.0), u, v)
        )
        A = torch.zeros_like(A, requires_grad=True)
        compiled = torch.compile(singular_triplet_cpp, fullgraph=True)
        result = compiled(A, u0=2 * u, v0=3 * v)
        torch.testing.assert_close(result, (A.new_tensor(0.0), u, v))
        fill = torch.zeros_like if zero_vectors else torch.ones_like
        torch.autograd.backward(result, (A.new_tensor(2.0), fill(u), fill(v)))
        torch.testing.assert_close(A.grad, 2 * torch.outer(u, v))


@pytest.mark.filterwarnings("ignore:No convergence")
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize(
    ("maxiter", "iterations"), [(1, 8), (8, 8), (15, 8), (16, 16), (17, 16)]
)
def test_maxiter_counts_iterations(
    impl: Callable[..., tuple[Tensor, Tensor, Tensor]], maxiter: int, iterations: int
) -> None:
    r"""`maxiter` counts power iterations, rounded down to a multiple of 8, but at least 8."""
    A = torch.tensor([[1.0, 0.0], [0.0, 0.99]], dtype=torch.float64)
    x = A.new_ones(2)
    # Starting from v=[1, 1], k iterations yield u ∝ [1, 0.99²ᵏ⁻¹] and v ∝ [1, 0.99²ᵏ].
    u = A.new_tensor([1.0, 0.99 ** (2 * iterations - 1)])
    v = A.new_tensor([1.0, 0.99 ** (2 * iterations)])
    u, v = u / u.norm(), v / v.norm()
    actual = impl(A, u0=x, v0=x, maxiter=maxiter, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual, (u.dot(A.mv(v)), u, v), atol=1e-12, rtol=0)


@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize("maxiter", [0, -1])
def test_nonpositive_maxiter_raises(
    impl: Callable[..., tuple[Tensor, Tensor, Tensor]], maxiter: int
) -> None:
    r"""Without any iterations, the result would depend on the starting vectors."""
    with pytest.raises(ValueError, match="maxiter must be a positive"):
        impl(torch.eye(2), maxiter=maxiter)


@pytest.mark.filterwarnings("error:No convergence")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize(
    ("A", "v0", "u", "v"),
    [
        pytest.param([[-2.0]], [3.0], [-1.0], [1.0], id="1x1"),
        pytest.param([[3.0, 4.0]], [1.0, 0.0], [1.0], [0.6, 0.8], id="row"),
        pytest.param([[3.0, 4.0]], [-1.0, 0.0], [-1.0], [-0.6, -0.8], id="row-flipped"),
        # Power iteration would divide by zero.
        pytest.param([[1.0, 1.0]], [1, -1], [1], [0.5**0.5] * 2, id="row-orthogonal"),
        pytest.param([[3.0], [4.0]], [2.0], [0.6, 0.8], [1.0], id="column"),
        pytest.param([[3.0], [4.0]], [-2.0], [-0.6, -0.8], [-1.0], id="column-flipped"),
        # At zero, the normalized starting vectors are returned.
        pytest.param([[0.0]], [-3.0], [1.0], [-1.0], id="1x1-zero"),
        pytest.param([[0.0, 0.0]], [3.0, 4.0], [1.0], [0.6, 0.8], id="row-zero"),
        pytest.param([[0.0], [0.0]], [-2.0], [0.5**0.5] * 2, [-1.0], id="column-zero"),
    ],
)
def test_single_row_or_column(
    impl: Callable[..., tuple[Tensor, Tensor, Tensor]],
    A: list[list[float]],
    v0: list[float],
    u: list[float],
    v: list[float],
    device: str,
) -> None:
    r"""A matrix with a single row or column is solved exactly, without iterating."""
    A_ = torch.tensor(A, dtype=torch.float64, device=device, requires_grad=True)
    fn = partial(impl, u0=A_.new_ones(len(u)), v0=A_.new_tensor(v0), maxiter=1)
    expected = (torch.linalg.vector_norm(A_), A_.new_tensor(u), A_.new_tensor(v))
    torch.testing.assert_close(fn(A_), expected, atol=1e-15, rtol=1e-15)
    if A_.mv(A_.new_tensor(v0)).any():  # otherwise, the sign of u and v jumps.
        torch.autograd.gradcheck(fn, (A_,))


_A = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize(
    "impls",
    [
        (singular_triplet_cpp, singular_triplet_py),
        (spectral_norm_cpp, spectral_norm_py),
    ],
    ids=["singular_triplet", "spectral_norm"],
)
@pytest.mark.parametrize(
    ("A", "kwargs", "error"),
    [
        pytest.param(_A[None], {}, TypeError, id="ndim"),
        pytest.param(_A.long(), {}, TypeError, id="integer"),
        pytest.param(_A, {"u0": torch.ones(3)}, TypeError, id="u0-shape"),
        pytest.param(_A, {"u0": torch.ones(2).double()}, TypeError, id="u0-dtype"),
        pytest.param(_A, {"v0": torch.ones(2)}, TypeError, id="v0-shape"),
        pytest.param(_A, {"v0": torch.ones(3).double()}, TypeError, id="v0-dtype"),
        pytest.param(_A, {"maxiter": 0}, ValueError, id="maxiter"),
        pytest.param(_A, {"atol": 0.0}, ValueError, id="atol"),
        pytest.param(_A, {"rtol": -1.0}, ValueError, id="rtol"),
        pytest.param(_A * math.nan, {"maxiter": 20}, RuntimeError, id="nan"),
        pytest.param(_A * math.inf, {"maxiter": 20}, RuntimeError, id="inf"),
        pytest.param(
            torch.diag(torch.tensor([1.0, 0.9999])), {"maxiter": 20}, None, id="slow"
        ),
        pytest.param(
            torch.diag(torch.tensor([1e-8, 0.9999e-8])),
            {"maxiter": 20},
            None,
            id="slow-tiny",
        ),
        pytest.param(_A, {}, None, id="converged"),
        pytest.param(_A * 0, {}, None, id="zero"),
    ],
)
def test_same_errors_and_warnings(
    impls: tuple[Callable[..., Any], Callable[..., Any]],
    A: Tensor,
    kwargs: dict[str, Any],
    error: type[Exception] | None,
) -> None:
    r"""The C++ and Python versions must emit identical errors and warnings."""
    options: dict[str, Any] = {
        "u0": A.new_ones(A.shape[0]),
        "v0": A.new_ones(A.shape[-1]),
        **kwargs,
    }
    messages = []
    for impl in impls:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            with pytest.raises(error) if error is not None else nullcontext() as exc:
                impl(A, **options)
        # C++ warnings additionally mention the source location.
        messages.append((
            None if exc is None else str(exc.value),
            [str(w.message).partition(" (Triggered internally")[0] for w in record],
        ))
    assert messages[0] == messages[1]


def random_rank_one_matrix(m: int, n: int) -> np.ndarray:
    rng = default_rng(seed=0)
    ustar = rng.standard_normal(m)
    vstar = rng.standard_normal(n)
    return np.outer(ustar, vstar)


def inner(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute the inner product."""
    return torch.einsum("..., ... ->", x, y)


def scaled_norm(x: Tensor) -> Tensor:
    r"""Scaled norm of a tensor."""
    return x.pow(2).mean().sqrt()


def align_signs(
    u: Tensor, v: Tensor, u_ref: Tensor, v_ref: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Flip singular vectors to match a reference orientation."""
    residual = (u - u_ref).norm() + (v - v_ref).norm()
    flipped_residual = (u + u_ref).norm() + (v + v_ref).norm()
    if residual <= flipped_residual:
        return u, v
    return -u, -v


def compute_singular_triplet_impl(
    impl: Callable[..., tuple[Tensor, Tensor, Tensor]],
    shape: tuple[int, int],
    **kwargs: Any,
) -> tuple[Tensor, Tensor]:
    r"""Test the spectral norm implementation."""
    m, n = shape
    A0 = torch.randn(m, n)

    # outer gradients
    g_s = torch.randn(())
    g_u = torch.randn(m)
    g_v = torch.randn(n)

    # Native Forward
    A_native = nn.Parameter(A0.clone())
    s_native, u_native, v_native = singular_triplet_native(A_native)

    # Native Backward
    r_native = inner(g_s, s_native) + inner(g_u, u_native) + inner(g_v, v_native)
    r_native.backward()

    # Native Gradient
    assert A_native.grad is not None
    g_native = A_native.grad.clone().detach()

    # Custom Forward
    A_custom = nn.Parameter(A0.clone())
    s_custom, u_custom, v_custom = impl(A_custom, **kwargs)

    # Custom Backward
    r_custom = inner(g_s, s_custom) + inner(g_u, u_custom) + inner(g_v, v_custom)
    r_custom.backward()

    # Custom Gradient
    assert A_custom.grad is not None
    g_custom = A_custom.grad.clone().detach()

    # Compute the errors
    err_value = (s_custom - s_native).norm() / s_native.norm()
    err_grads = (g_custom - g_native).norm() / g_native.norm()

    return err_value, err_grads


CORRECTNESS_SINGULAR_TRIPLETS = {
    "native": singular_triplet_native,
    "py+compiled": torch.compile(singular_triplet_py),
    "cpp+compiled": torch.compile(singular_triplet_cpp),
    "py": singular_triplet_py,
    "cpp": singular_triplet_cpp,
}
CORRECTNESS_SHAPES: list[tuple[int, int]] = [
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


class TestBasic:
    RANK_ONE_SHAPES: list[tuple[int, int]] = [
        (1, 1),
        (1, 2),
        (1, 4),
        (1, 16),
        (1, 64),
        (1, 256),
        (2, 1),
        (4, 1),
        (16, 1),
        (64, 1),
        (256, 1),
    ]
    SHAPES: list[tuple[int, int]] = [
        # square matrices
        (2, 2),
        (4, 4),
        (16, 16),
        (64, 64),
        (256, 256),
        # rectangular matrices
        (16, 64),
        (256, 64),
    ]
    DIMS = [2, 4, 16, 64, 256]
    ATOL = 1e-3
    RTOL = 1e-5

    SVD_METHODS: dict[str, Callable] = {
        "numpy_svd": np.linalg.svd,
        "scipy_svd": scipy.linalg.svd,
        "torch_svd": torch.linalg.svd,
        "imtskit_svd": singular_triplet,
    }

    @pytest.mark.parametrize("seed", SEEDS_5, ids="seed={}".format)
    @pytest.mark.parametrize(
        ("atol", "rtol"), [pytest.param(ATOL, RTOL, id=f"atol={ATOL},rtol={RTOL}")]
    )
    @pytest.mark.parametrize("shape", SHAPES, ids=lambda shape: f"{shape=}")
    @pytest.mark.parametrize("method", SVD_METHODS)
    def test_svd_rank_one(
        self,
        method: str,
        *,
        shape: tuple[int, int],
        seed: int,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Checks that the singular triplet method works for rank one matrices."""
        torch.manual_seed(seed)
        m, n = shape
        matrix = random_rank_one_matrix(m, n)

        match self.SVD_METHODS[method]:
            case scipy.linalg.svd:
                A = matrix
                U, S, Vh = scipy.linalg.svd(A)
                # cols of U = LSV, rows of Vh: RSV
                u, s, v = U[:, 0], S[0], Vh[0, :]
                assert np.allclose(s * np.outer(u, v), A, atol=atol, rtol=rtol)
            case np.linalg.svd:
                A = matrix
                U, S, Vh = np.linalg.svd(A)
                # cols of U = LSV, rows of Vh: RSV
                u, s, v = U[:, 0], S[0], Vh[0, :]
                assert np.allclose(s * np.outer(u, v), A, atol=atol, rtol=rtol)
            case torch.linalg.svd:
                B = torch.from_numpy(matrix)
                U, S, Vh = torch.linalg.svd(B)
                # cols of U = LSV, rows of Vh: RSV
                u, s, v = U[:, 0], S[0], Vh[0, :]
                assert torch.allclose(s * torch.outer(u, v), B, atol=atol, rtol=rtol)
            case imtskit_special.singular_triplet:
                B = torch.from_numpy(matrix)
                s, u, v = singular_triplet(B)
                assert torch.allclose(s * torch.outer(u, v), B, atol=atol, rtol=rtol)
            case _:
                raise ValueError(f"Unknown method: {method}")

    @pytest.mark.xfail(reason="Matrices badly conditioned.")
    @pytest.mark.parametrize("value_tol", [1e-5])
    @pytest.mark.parametrize("grads_tol", [1e-3])
    def test_grad(self, value_tol: float, grads_tol: float) -> None:
        r"""Test the singular triplet."""
        err_vals = []
        err_grad = []
        torch.manual_seed(0)
        for _ in range(100):
            m, n = 32, 32
            err_value, err_grads = compute_singular_triplet_impl(
                singular_triplet, (m, n)
            )
            err_vals.append(err_value.item())
            err_grad.append(err_grads.item())
        avgerr_vals = sum(err_vals) / len(err_vals)
        avgerr_grad = sum(err_grad) / len(err_grad)
        print(f"Average Error:: {avgerr_vals:.3e}, grad: {avgerr_grad:.3e}")
        assert avgerr_vals < value_tol, f"Value error {avgerr_vals:.3e} > {value_tol=}"
        assert avgerr_grad < grads_tol, f"Grad error {avgerr_grad:.3e} > {grads_tol=}"
        print("All tests passed.")

    @pytest.mark.skip(reason="Expensive and covered by other tests.")
    @pytest.mark.parametrize("device", DEVICES, ids=str)
    @pytest.mark.parametrize("shape", SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
    def test_value_and_grad(self, device: str, shape: tuple[int, int]) -> None:
        r"""Test the singular triplet implementation."""
        m, n = shape
        A0 = torch.randn(m, n, device=device)
        xi = torch.randn(1, device=device)
        phi = torch.randn(m, device=device)
        psi = torch.randn(n, device=device)
        cond = torch.linalg.cond(A0)

        # Native Forward
        A_native = nn.Parameter(A0.clone())
        with timer() as time:
            s_native, u_native, v_native = singular_triplet_native(A_native)
        time_val_native = time.elapsed_time

        # Native Backward
        with timer() as time:
            r_native = xi * s_native + phi.dot(u_native) + psi.dot(v_native)
            r_native.backward()
            assert A_native.grad is not None
            g_native = A_native.grad.clone().detach()
        time_grad_native = time.elapsed_time

        # Custom Forward
        A_custom = nn.Parameter(A0.clone())
        with timer() as time:
            s_custom, u_custom, v_custom = singular_triplet(A_custom)
        time_val_custom = time.elapsed_time

        # Adjust signs so they match
        if (u_custom - u_native).norm() > (u_custom + u_native).norm():
            u_custom = -1 * u_custom
            v_custom = -1 * v_custom

        # Custom Backward
        with timer() as time:
            # NOTE: We flip signs if appropriate to match the native implementation
            r_custom = xi * s_custom + phi.dot(u_custom) + psi.dot(v_custom)
            r_custom.backward()
            assert A_custom.grad is not None
            g_custom = A_custom.grad.clone().detach()
        time_grad_custom = time.elapsed_time

        err_s = (s_custom - s_native).norm() / s_native.norm()
        err_u = (u_custom - u_native).norm() / u_native.norm()
        err_v = (v_custom - v_native).norm() / v_native.norm()
        err_grads = (g_custom - g_native).norm() / g_native.norm()

        print(f"{shape=}  {device=}  {cond=}")
        print(
            f"ERRORS: value: {err_s:.4%}/{err_u:.4%}/{err_v:.4%}, grad: {err_grads:.4%}"
        )
        print(
            f"TIME (native): value: {time_val_native:.4f}, grad: {time_grad_native:.4f}"
        )
        print(
            f"TIME (custom): value: {time_val_custom:.4f}, grad: {time_grad_custom:.4f}"
        )
        print(
            (g_native - xi * torch.outer(u_native, v_native)).norm() / g_native.norm()
        )
        print(
            (g_custom - xi * torch.outer(u_custom, v_custom)).norm() / g_custom.norm()
        )

        assert s_custom > 0, "Singular value is non-positive."
        assert err_s < 1e-4, "Large error in spectral norm value"
        assert err_u < 1e-3, "Large error in left singular vector"
        assert err_v < 1e-3, "Large error in right singular vector"
        assert err_grads < 1e-2, "Large error in spectral norm gradient"
        assert time_grad_custom < 1.2 * time_grad_native, "Custom backward is too slow"


@pytest.mark.parametrize("seed", SEEDS_5, ids="seed={}".format)
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", CORRECTNESS_SINGULAR_TRIPLETS)
class TestCorrectness(TestSuite):
    SINGULAR_TRIPLETS = CORRECTNESS_SINGULAR_TRIPLETS
    ATOL = 1e-3
    RTOL = 1e-5
    SHAPES = CORRECTNESS_SHAPES

    def check_forward_pass(
        self,
        case: ExampleWithKnownSVD,
        sigma: Tensor,
        u: Tensor,
        v: Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        r"""Check that two singular triplets agree up to a common sign flip."""
        A = case.value
        sigma_ref = case.sigma
        assert u.isfinite().all()
        assert v.isfinite().all()
        assert sigma.isfinite().all()
        assert (sigma > 0).all()
        self.assert_close(sigma, sigma_ref, atol=atol, rtol=rtol)
        self.assert_close(u.norm(), 1.0, atol=atol, rtol=rtol)
        self.assert_close(v.norm(), 1.0, atol=atol, rtol=rtol)
        self.assert_close(A.mv(v), sigma * u, atol=atol, rtol=rtol)
        self.assert_close(A.T.mv(u), sigma * v, atol=atol, rtol=rtol)

        if case.S.shape[-1] >= 2:
            spectral_gap = case.S[..., 0] - case.S[..., 1]
            if spectral_gap <= atol + rtol * sigma_ref.abs():
                return

        u_ref = case.u
        v_ref = case.v
        u, v = align_signs(u, v, u_ref, v_ref)
        self.assert_close(u, u_ref, atol=atol, rtol=rtol)
        self.assert_close(v, v_ref, atol=atol, rtol=rtol)

    def check_backward_pass(
        self,
        case: ExampleWithKnownSVD,
        sigma: Tensor,
        *,
        atol: float,
        rtol: float,
    ) -> None:
        # note: we do not backward through u and v since this is too unstable.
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
        r"""Test the dominant singular triplet and its VJP for rank-one matrices."""
        impl = self.SINGULAR_TRIPLETS[method]
        case = ExampleWithKnownSVD.rank_one(
            shape, dtype=torch.float, device=device, rng=seed
        )
        u0, v0 = case.initial_vectors(seed)
        sigma, u, v = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, u, v, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_diagonal(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""Test the dominant singular triplet and its VJP for diagonal matrices."""
        impl = self.SINGULAR_TRIPLETS[method]
        case = ExampleWithKnownSVD.diagonal(shape, dtype=torch.float, device=device)
        u0, v0 = case.initial_vectors(seed)
        sigma, u, v = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, u, v, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_quasi_gaussian(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""Test the dominant singular triplet and its VJP for random matrices."""
        impl = self.SINGULAR_TRIPLETS[method]
        case = ExampleWithKnownSVD.quasi_gaussian(
            shape, dtype=torch.float, device=device, rng=seed
        )
        u0, v0 = case.initial_vectors(seed)
        sigma, u, v = impl(case.value, u0=u0, v0=v0)
        self.check_forward_pass(case, sigma, u, v, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)

    def test_repeated_singular_values(
        self,
        method: str,
        *,
        device: str | torch.device,
        shape: tuple[int, int],
        seed: int,
    ) -> None:
        r"""Test only the value and spectral-norm subgradient in the degenerate case."""
        impl = self.SINGULAR_TRIPLETS[method]

        case = ExampleWithKnownSVD.repeated_singular_values(
            shape, dtype=torch.float, device=device, rng=seed
        )
        A = case.value
        sigma, u, v = impl(A)
        self.check_forward_pass(case, sigma, u, v, atol=self.ATOL, rtol=self.RTOL)
        self.check_backward_pass(case, sigma, atol=self.ATOL, rtol=self.RTOL)
