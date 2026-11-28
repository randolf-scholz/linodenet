from collections.abc import Callable

import pytest
import torch
from torch.testing._comparison import get_tolerances

from imtskit.domains.base import Tolerance
from imtskit.domains.tensor_tests import is_nonzero_tensor
from imtskit.domains.vector_tests import is_nonzero_vector


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.int64])
def test_integral_tolerances_require_explicit_values(dtype: torch.dtype) -> None:
    r"""Integral dtypes have no inferred numerical tolerance."""
    with pytest.raises(KeyError):
        Tolerance.infer(dtype)


@pytest.mark.parametrize("dtype", Tolerance.DEFAULTS, ids=str)
@pytest.mark.parametrize(("rtol", "atol"), [(None, None), (0.0, 0.0), (1e-3, 1e-5)])
def test_get_tolerances_matches_torch(
    dtype: torch.dtype,
    rtol: float | None,
    atol: float | None,
) -> None:
    r"""Match PyTorch defaults, mixed-dtype maxima, and explicit overrides."""
    expected_rtol, expected_atol = get_tolerances(dtype, rtol=rtol, atol=atol)
    actual = Tolerance.infer(dtype, rtol=rtol, atol=atol)
    assert actual.rtol == expected_rtol
    assert actual.atol == expected_atol


@pytest.mark.parametrize("check", [is_nonzero_vector, is_nonzero_tensor])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nonzero_checks_infer_tolerances(
    check: Callable[..., torch.Tensor], dtype: torch.dtype
) -> None:
    r"""Use dtype defaults while preserving explicit tolerances and exact checks."""
    x = torch.tensor([0.0, 5e-6], dtype=dtype)

    assert check(x).item() == (dtype == torch.float64)
    assert check(x, atol=0.0, rtol=0.0).item()
    assert not check(x, atol=1e-4, rtol=0.0).item()
    with pytest.raises(ValueError, match="Both 'rtol' and 'atol'"):
        check(x, atol=1e-4)
