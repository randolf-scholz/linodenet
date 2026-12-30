import math
import warnings
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from imtskit_special import SingularTripletResult, singular_triplet, spectral_norm
from imtskit_special.compiled import singular_triplet as singular_triplet_cpp
from imtskit_special.fallbacks import singular_triplet as singular_triplet_py
from imtskit_special.fallbacks.singular_triplet import ALGORITHMS
from tests.testing import DEVICES, SEEDS_5, TestSuite
from tests.testing.examples import ExampleWithKnownSVD

from .fixtures import Inputs, Operator, TestOperatorRegistration

_cpp_only = pytest.mark.parametrize(
    "op",
    [torch.ops.imtskit_special.singular_triplet.default],
    indirect=True,
    ids=["cpp"],
)
_each_algorithm = pytest.mark.parametrize("algorithm", ALGORITHMS)


def spectral_norm_native(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,  # ruff: ignore[ARG001]
    v0: Tensor | None = None,  # ruff: ignore[ARG001]
    maxiter: int | None = None,  # ruff: ignore[ARG001]
    atol: float = 1e-6,  # ruff: ignore[ARG001]
    rtol: float = 1e-6,  # ruff: ignore[ARG001]
) -> Tensor:
    r"""Computes the spectral norm."""
    return torch.linalg.matrix_norm(A, ord=2)


def singular_triplet_native(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,  # ruff: ignore[ARG001]
    v0: Tensor | None = None,  # ruff: ignore[ARG001]
    maxiter: int | None = None,  # ruff: ignore[ARG001]
    atol: float = 1e-6,  # ruff: ignore[ARG001]
    rtol: float = 1e-6,  # ruff: ignore[ARG001]
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Computes the singular triplet."""
    U, S, Vh = torch.linalg.svd(A)
    # cols of U = LSV, rows of Vh: RSV
    return S[0], U[:, 0], Vh[0, :]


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
    @_each_algorithm
    def test_gradcheck(
        self, algorithm: str, impl: Callable[..., Any], device: str, *, transpose: bool
    ) -> None:
        r"""Check all three Jacobians away from repeated singular values."""
        A = torch.tensor(
            [[3.0, 4.0, 1.0], [1.0, -1.0, 2.0]], dtype=torch.float64, device=device
        )
        A = (A.mT if transpose else A).contiguous().requires_grad_()
        m, n = A.shape
        fn = partial(
            impl,
            u0=A.new_ones(m),
            v0=A.new_ones(n),
            atol=1e-12,
            rtol=1e-12,
            algorithm=algorithm,
        )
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
    impl: Callable[..., SingularTripletResult], maxiter: int, iterations: int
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
    impl: Callable[..., SingularTripletResult], maxiter: int
) -> None:
    r"""Without any iterations, the result would depend on the starting vectors."""
    with pytest.raises(ValueError, match="maxiter must be a positive"):
        impl(torch.eye(2), maxiter=maxiter)


@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@_each_algorithm
def test_scale_invariance(
    algorithm: str, impl: Callable[..., SingularTripletResult], scale: float
) -> None:
    r"""The accuracy must not depend on the magnitude of the input."""
    A = scale * torch.tensor([[3.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    x = A.new_ones(2)
    actual = impl(A, u0=x, v0=x, algorithm=algorithm)
    torch.testing.assert_close(actual.sigma, A[0, 0], atol=0, rtol=1e-9)


@pytest.mark.filterwarnings("ignore:No convergence")
@_each_algorithm
def test_compile_fallback_loop(algorithm: str) -> None:
    r"""The loop of the Python fallback must give the same result when compiled."""
    fn = ALGORITHMS[algorithm]
    A = torch.randn(8, 4, dtype=torch.float64)
    u = torch.randn(8, dtype=torch.float64)
    v = torch.randn(4, dtype=torch.float64)
    expected = fn(A, u, v, 80, 1e-6, 1e-6)
    actual = torch.compile(fn)(A, u, v, 80, 1e-6, 1e-6)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize("shape", [(3, 2), (1, 3), (3, 1), (1, 1)], ids=str)
@pytest.mark.parametrize("scale", [0.0, 1.0], ids=["zero", "nonzero"])
@_each_algorithm
def test_initial_vectors_unchanged(
    algorithm: str,
    scale: float,
    shape: tuple[int, int],
    impl: Callable[..., SingularTripletResult],
) -> None:
    r"""The initial vectors must neither be modified nor share memory with the result."""
    A = scale * (torch.eye(*shape) + 1)
    u0, v0 = A.new_ones(shape[0]), A.new_ones(shape[1])  # not normalized
    u0_ref, v0_ref = u0.clone(), v0.clone()
    _, u, v = impl(A, u0=u0, v0=v0, algorithm=algorithm)
    torch.testing.assert_close([u.norm(), v.norm()], [A.new_tensor(1.0)] * 2)
    u.zero_()
    v.zero_()
    assert u0.equal(u0_ref)
    assert v0.equal(v0_ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@_each_algorithm
def test_half_precision(
    algorithm: str,
    impl: Callable[..., SingularTripletResult],
    dtype: torch.dtype,
    device: str,
) -> None:
    r"""Intermediate results must not overflow, although σ² exceeds the range of float16."""
    A = torch.ones(512, 512, dtype=dtype, device=device)
    A[0, 0] = 0.5
    x = torch.arange(1.0, 513.0, dtype=dtype, device=device) / 512
    actual = impl(A, u0=x, v0=x, atol=1e-2, rtol=1e-2, algorithm=algorithm)
    torch.testing.assert_close(actual.sigma, A.new_tensor(512.0), atol=0, rtol=1e-2)


@pytest.mark.filterwarnings("error:No convergence")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
def test_one_sided_small_gap(
    impl: Callable[..., SingularTripletResult], dtype: torch.dtype, device: str
) -> None:
    r"""If σ₁ ≈ σ₂, one-sided ascent must need far fewer iterations than power iteration."""
    S = torch.linspace(0.9, 0.0, 64, dtype=dtype, device=device)
    S[:2] = S.new_tensor([1.0, 0.999])
    generator = torch.Generator().manual_seed(0)
    u0, v0 = torch.randn(2, 64, dtype=dtype, generator=generator).to(device)
    fn = partial(impl, S.diag(), u0=u0, v0=v0, maxiter=200)
    with pytest.warns(UserWarning, match="No convergence"):
        fn(algorithm="power")
    result = fn(algorithm="one_sided")
    torch.testing.assert_close(result.sigma, S[0])
    torch.testing.assert_close(result.v[0].abs(), S[0], atol=1e-3, rtol=0)


@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@pytest.mark.parametrize("v0", [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], ids=["Av=0", "v=v₂"])
def test_one_sided_uses_u0(
    impl: Callable[..., SingularTripletResult], v0: list[float]
) -> None:
    r"""A good $u₀$ must rescue a $v₀$ from which power iteration cannot succeed."""
    A = torch.diag(torch.tensor([3.0, 2.0, 0.0]))
    result = impl(A, u0=A.new_ones(3), v0=A.new_tensor(v0), algorithm="one_sided")
    torch.testing.assert_close(result.sigma, A[0, 0])


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
def test_one_sided_export(
    impl: Callable[..., SingularTripletResult], *, strict: bool
) -> None:
    r"""See `TestRegistration` for the power iteration."""

    class Model(nn.Module):
        def forward(self, A: Tensor, u0: Tensor, v0: Tensor) -> SingularTripletResult:
            return impl(A, u0=u0, v0=v0, algorithm="one_sided")

    A = torch.tensor([[3.0, 4.0, 1.0], [1.0, -1.0, 2.0]], requires_grad=True)
    inputs = (A, A.new_ones(2), A.new_ones(3))
    exported = torch.export.export(Model(), inputs, strict=strict).module()
    actual, expected = exported(*inputs), Model()(*inputs)
    torch.testing.assert_close(actual, expected)
    (grad,) = torch.autograd.grad(torch.cat([x.ravel() for x in actual]).sum(), A)
    (grad_ref,) = torch.autograd.grad(torch.cat([x.ravel() for x in expected]).sum(), A)
    torch.testing.assert_close(grad, grad_ref)


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("device", DEVICES)
@_each_algorithm
def test_spectral_norm(algorithm: str, device: str, *, compiled: bool) -> None:
    r"""`spectral_norm` returns only σ, with gradient uvᵀ."""
    A = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]], device=device)
    A.requires_grad_()
    kwargs: dict[str, Any] = {
        "u0": A.new_ones(2),
        "v0": A.new_ones(3),
        "algorithm": algorithm,
    }
    fn = torch.compile(spectral_norm, fullgraph=True) if compiled else spectral_norm
    sigma = fn(A, **kwargs)
    assert isinstance(sigma, Tensor)
    torch.testing.assert_close(sigma, singular_triplet(A, **kwargs).sigma)
    torch.testing.assert_close(sigma, spectral_norm_native(A))
    sigma.backward()
    torch.testing.assert_close(A.grad, A.new_tensor([[0.6, 0.8, 0.0], [0.0, 0.0, 0.0]]))


@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
@_each_algorithm
def test_second_derivative(
    algorithm: str, impl: Callable[..., SingularTripletResult]
) -> None:
    r"""The gradient uvᵀ of σ must itself be differentiable."""
    A = torch.tensor([[3.0, 4.0, 1.0], [1.0, -1.0, 2.0]], dtype=torch.float64)
    A.requires_grad_()
    fn = partial(
        impl,
        u0=A.new_ones(2),
        v0=A.new_ones(3),
        atol=1e-12,
        rtol=1e-12,
        algorithm=algorithm,
    )
    torch.autograd.gradgradcheck(lambda x: fn(x).sigma, (A,))


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize("impl", [singular_triplet_cpp, singular_triplet_py])
def test_named_result(
    impl: Callable[..., SingularTripletResult], *, compiled: bool
) -> None:
    fn = torch.compile(impl, fullgraph=True) if compiled else impl
    result = fn(torch.tensor([[0.0, 2.0], [0.0, 0.0]]), v0=torch.ones(2))
    assert isinstance(result, SingularTripletResult)
    torch.testing.assert_close(result.sigma, torch.tensor(2.0))
    torch.testing.assert_close(result.u, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(result.v, torch.tensor([0.0, 1.0]))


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
@_each_algorithm
def test_single_row_or_column(
    algorithm: str,
    impl: Callable[..., SingularTripletResult],
    A: list[list[float]],
    v0: list[float],
    u: list[float],
    v: list[float],
    device: str,
) -> None:
    r"""A matrix with a single row or column is solved exactly, without iterating."""
    A_ = torch.tensor(A, dtype=torch.float64, device=device, requires_grad=True)
    fn = partial(
        impl,
        u0=A_.new_ones(len(u)),
        v0=A_.new_tensor(v0),
        maxiter=1,
        algorithm=algorithm,
    )
    expected = (torch.linalg.vector_norm(A_), A_.new_tensor(u), A_.new_tensor(v))
    torch.testing.assert_close(fn(A_), expected, atol=1e-15, rtol=1e-15)
    if A_.mv(A_.new_tensor(v0)).any():  # otherwise, the sign of u and v jumps.
        torch.autograd.gradcheck(fn, (A_,))


_A = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 1.0]])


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
        pytest.param(_A, {"algorithm": "foo"}, ValueError, id="algorithm"),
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
@_each_algorithm
def test_same_errors_and_warnings(
    algorithm: str, A: Tensor, kwargs: dict[str, Any], error: type[Exception] | None
) -> None:
    r"""The C++ and Python versions must emit identical errors and warnings."""
    options: dict[str, Any] = {
        "u0": A.new_ones(A.shape[0]),
        "v0": A.new_ones(A.shape[-1]),
        "algorithm": algorithm,
        **kwargs,
    }
    messages = []
    for impl in (singular_triplet_cpp, singular_triplet_py):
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


def inner(x: Tensor, y: Tensor) -> Tensor:
    r"""Compute the inner product."""
    return torch.einsum("..., ... ->", x, y)


def align_signs(
    u: Tensor, v: Tensor, u_ref: Tensor, v_ref: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Flip singular vectors to match a reference orientation."""
    residual = (u - u_ref).norm() + (v - v_ref).norm()
    flipped_residual = (u + u_ref).norm() + (v + v_ref).norm()
    if residual <= flipped_residual:
        return u, v
    return -u, -v


CORRECTNESS_SINGULAR_TRIPLETS = {
    "native": singular_triplet_native,
    "py+compiled": torch.compile(singular_triplet_py),
    "cpp+compiled": torch.compile(singular_triplet_cpp),
    "py": singular_triplet_py,
    "cpp": singular_triplet_cpp,
    "py+one_sided": partial(singular_triplet_py, algorithm="one_sided"),
    "cpp+one_sided": partial(singular_triplet_cpp, algorithm="one_sided"),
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


class TestNativeComparison:
    r"""Compare average errors of values and gradients with the native SVD."""

    VALUE_TOL = 1e-5
    GRADS_TOL = 1e-3

    def check_average_errors(
        self, shape: tuple[int, int], loss: Callable[..., Tensor]
    ) -> None:
        torch.manual_seed(0)
        value_errors = []
        grads_errors = []
        for _ in range(100):
            A = torch.randn(shape)
            g_sigma, g_matrix = torch.randn(()), torch.randn(shape)
            results = []
            for impl in (singular_triplet, singular_triplet_native):
                x = nn.Parameter(A.clone())
                sigma, u, v = impl(x)
                loss(g_sigma, g_matrix, sigma, u, v).backward()
                assert x.grad is not None
                results.append((sigma.detach(), x.grad))
            (value, grad), (value_ref, grad_ref) = results
            value_errors.append((value - value_ref).norm() / value_ref.norm())
            grads_errors.append((grad - grad_ref).norm() / grad_ref.norm())
        assert torch.stack(value_errors).mean() < self.VALUE_TOL
        assert torch.stack(grads_errors).mean() < self.GRADS_TOL

    def test_backward_sigma(self) -> None:
        r"""Only σ receives a gradient."""
        self.check_average_errors(
            (16, 16), lambda g_sigma, _, sigma, *__: g_sigma * sigma
        )

    def test_backward_triplet(self) -> None:
        r"""σ, u and v receive gradients. The loss is invariant to the sign of u and v."""
        self.check_average_errors((32, 32), ExampleWithKnownSVD.singular_triplet_loss)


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
        r"""Check the gradient of σ. See `test_backward_triplet` for u and v."""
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


@pytest.mark.parametrize("seed", SEEDS_5, ids="seed={}".format)
@pytest.mark.parametrize("shape", CORRECTNESS_SHAPES, ids=lambda x: f"{x[0]}x{x[1]}")
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "method", [name for name in CORRECTNESS_SINGULAR_TRIPLETS if name != "native"]
)
@pytest.mark.parametrize("kind", ["rank_one", "diagonal", "quasi_gaussian"])
def test_backward_triplet(
    kind: str, method: str, *, device: str, shape: tuple[int, int], seed: int
) -> None:
    r"""Check the VJP if σ, u and v all receive gradients.

    The VJP of u and v is only accurate if u and v are, so this needs double precision. The
    loss only depends on σ and uvᵀ, so it is invariant to the sign of u and v.
    """
    kwargs: dict[str, Any] = {"dtype": torch.float64, "device": device}
    if kind != "diagonal":
        kwargs["rng"] = seed
    case = getattr(ExampleWithKnownSVD, kind)(shape, **kwargs)
    A = case.value
    u0, v0 = case.initial_vectors(seed)
    generator = torch.Generator().manual_seed(seed)
    g_sigma = torch.randn((), dtype=A.dtype, generator=generator).to(device)
    g_matrix = torch.randn(shape, dtype=A.dtype, generator=generator).to(device)

    impl = CORRECTNESS_SINGULAR_TRIPLETS[method]
    result = impl(A, u0=u0, v0=v0, atol=1e-10, rtol=1e-10)
    case.singular_triplet_loss(g_sigma, g_matrix, *result).backward()

    u, _, v = case.singular_triplet
    expected = case.singular_triplet_vjp(g_matrix.mv(v), g_sigma, g_matrix.mT.mv(u))
    torch.testing.assert_close(A.grad, expected, atol=1e-6, rtol=1e-6)
