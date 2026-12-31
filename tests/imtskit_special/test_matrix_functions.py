from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo.compiled_autograd import _enable as enable_compiled_autograd
from torch.autograd import gradcheck

from imtskit_special import matrix_log
from tests.testing import DEVICES, DTYPES, SEEDS_10

from .fixtures import Inputs, Operator, TestOperatorRegistration

matrix_log_cpp = torch.ops.imtskit_special.matrix_log
IMPLS = {"cpp": matrix_log_cpp, "python": matrix_log}


class TestRegistration(TestOperatorRegistration):
    @pytest.fixture(params=[matrix_log_cpp.default, matrix_log], ids=["cpp", "python"])
    def op(self, request: pytest.FixtureRequest) -> Operator:
        return request.param

    def make_inputs(self, device: str) -> Inputs:
        x = torch.tensor(
            [[2.0, 0.3, 0.1], [0.2, 3.0, 0.4], [0.1, 0.5, 5.0]],
            device=device,
            requires_grad=True,
        )
        return (x,), {}

    def test_compiled_backward(
        self, model: nn.Module, inputs: Inputs, backend: str
    ) -> None:
        r"""Omit the combination of a compiled forward and compiled autograd.

        Dynamo does not support the higher order operator `with_effects`, which AOTAutograd
        emits for the error check in `torch.linalg.solve`.
        """
        expected = self._backward(model, inputs)
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        torch.testing.assert_close(self._backward(compiled, inputs), expected)
        with enable_compiled_autograd(torch.compile(backend=backend, fullgraph=True)):
            torch.testing.assert_close(self._backward(model, inputs), expected)


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", [(4, 4), (8, 5, 5), (2, 3, 1, 1), (0, 3, 3)], ids=str)
def test_cpp_matches_python(
    shape: tuple[int, ...], dtype: torch.dtype, device: str
) -> None:
    torch.manual_seed(0)
    x = torch.matrix_exp(0.3 * torch.randn(shape, dtype=dtype, device=device))
    torch.testing.assert_close(matrix_log_cpp(x), matrix_log(x))


@pytest.mark.parametrize("device", DEVICES, ids=str)
@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS)
def test_gradcheck(impl: Callable[[Tensor], Tensor], device: str) -> None:
    torch.manual_seed(0)
    noise = 0.1 * torch.randn(2, 3, 3, dtype=torch.float64, device=device)
    x = noise + torch.arange(1, 4, dtype=torch.float64, device=device).diag()
    gradcheck(impl, (x.requires_grad_(),))


@pytest.mark.parametrize("shape", [(3,), (2, 3)], ids=str)
def test_cpp_rejects_invalid_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="must have shape"):
        matrix_log_cpp(torch.ones(shape))


def _skew_symmetric(x: Tensor, /) -> Tensor:
    return 0.5 * (x - x.mT)


@pytest.mark.parametrize("impl", IMPLS.values(), ids=IMPLS)
@torch.no_grad()
def test_matrix_log_roundtrip(impl: Callable[[Tensor], Tensor]) -> None:
    for seed in SEEDS_10:
        torch.manual_seed(seed)
        x = torch.randn(8, 5, 5)
        y = torch.matrix_exp(_skew_symmetric(x))
        z = impl(y)

        torch.testing.assert_close(
            torch.matrix_exp(z),
            y.to(dtype=z.dtype),
            atol=1e-5,
            rtol=1e-5,
        )
