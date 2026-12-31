r"""Tests for the noniterative principal eigenvector of symmetric 3×3 matrices."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor
from torch._dynamo.exc import Unsupported
from torch.autograd import gradcheck

from imtskit_special.fallbacks import principal_eigenvector3
from tests.testing import DEVICES, DTYPES

from .fixtures import Inputs, Operator, TestOperatorRegistration

principal_eigenvector3_cpp = torch.ops.imtskit_special.principal_eigenvector3
IMPLS = {"cpp": principal_eigenvector3_cpp, "python": principal_eigenvector3}

# Both signs of det(B), repeated smallest, repeated largest and all equal eigenvalues.
SPECTRA = {
    "positive_det": (5.0, -1.0, -2.0),
    "negative_det": (2.0, 1.0, -5.0),
    "zero_det": (1.0, 0.0, -1.0),
    "repeated_smallest": (3.0, 1.0, 1.0),
    "repeated_largest": (3.0, 3.0, 1.0),
    "identity": (2.0, 2.0, 2.0),
    "zero": (0.0, 0.0, 0.0),
}


def _make_symmetric(spectrum: tuple[float, ...], dtype: torch.dtype) -> Tensor:
    r"""Batch of matrices with the given eigenvalues. The first one is diagonal."""
    torch.manual_seed(0)
    Q = torch.linalg.qr(torch.randn(16, 3, 3, dtype=torch.float64)).Q
    Q[0] = torch.eye(3)
    A = (Q * torch.tensor(spectrum, dtype=torch.float64)) @ Q.mT
    return (0.5 * (A + A.mT)).to(dtype)


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture(
        params=[principal_eigenvector3_cpp.default, principal_eigenvector3],
        ids=["cpp", "python"],
    )
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param

    @pytest.fixture(autouse=True)
    def _mark_unsupported(
        self, request: pytest.FixtureRequest, op: Operator, device: str
    ) -> None:
        if (
            request.node.originalname == "test_compiled_backward"
            and op is principal_eigenvector3
            and device == "cuda"
        ):
            request.applymarker(
                pytest.mark.xfail(
                    raises=Unsupported,
                    strict=True,
                    reason="Compiled autograd tries to trace `traceback.walk_tb`",
                )
            )

    def make_inputs(self, device: str) -> Inputs:
        A = torch.stack([
            _make_symmetric(SPECTRA[key], torch.float32)[1]
            for key in ("positive_det", "negative_det")
        ])
        return (A.to(device).requires_grad_(),), {}


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("spectrum", SPECTRA.values(), ids=SPECTRA)
class TestCorrectness:
    @pytest.mark.parametrize("scale", [1e-30, 1.0, 1e30], ids=str)
    @pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS)
    def test_is_principal_eigenvector(
        self,
        impl: Callable[[Tensor], Tensor],
        scale: float,
        spectrum: tuple[float, ...],
        dtype: torch.dtype,
        device: str,
    ) -> None:
        A = _make_symmetric(spectrum, dtype).to(device)
        x = impl(A * scale)
        tol = 50 * torch.finfo(dtype).eps
        torch.testing.assert_close(
            x.norm(dim=-1), x.new_ones(len(x)), atol=tol, rtol=0.0
        )
        residual = (A @ x[..., None]).squeeze(-1) - max(spectrum) * x
        torch.testing.assert_close(
            residual,
            torch.zeros_like(x),
            atol=tol * max(1, *map(abs, spectrum)),
            rtol=0,
        )

    def test_cpp_matches_python(
        self, spectrum: tuple[float, ...], dtype: torch.dtype, device: str
    ) -> None:
        if spectrum[0] == spectrum[1]:
            pytest.skip("The principal eigenvector is not unique")
        A = _make_symmetric(spectrum, dtype).to(device)
        for x in (A, A[1], A.view(2, 8, 3, 3), A[:0]):  # batched, single, nested, empty
            torch.testing.assert_close(
                principal_eigenvector3_cpp(x), principal_eigenvector3(x)
            )


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("key", ["positive_det", "negative_det", "repeated_smallest"])
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS)
def test_gradcheck(impl: Callable[[Tensor], Tensor], key: str, device: str) -> None:
    A = _make_symmetric(SPECTRA[key], torch.float64)[1:4].to(device)
    # Symmetrize inside, since the function is only defined for symmetric matrices.
    gradcheck(lambda x: impl(0.5 * (x + x.mT)), (A.requires_grad_(),))


@pytest.mark.parametrize("shape", [(3,), (4, 4), (3, 2)], ids=str)
def test_cpp_rejects_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="must have shape"):
        principal_eigenvector3_cpp(torch.ones(shape))
