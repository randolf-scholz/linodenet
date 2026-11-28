import pytest
import torch
from torch.testing._comparison import get_tolerances

from imtskit.domains.base import Tolerance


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
