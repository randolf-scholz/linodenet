import torch
from torch import Tensor

from imtskit_special import matrix_log
from tests.testing import SEEDS_10


def _skew_symmetric(x: Tensor, /) -> Tensor:
    return 0.5 * (x - x.mT)


@torch.no_grad()
def test_matrix_log_roundtrip() -> None:
    for seed in SEEDS_10:
        torch.manual_seed(seed)
        x = torch.randn(8, 5, 5)
        y = torch.matrix_exp(_skew_symmetric(x))
        z = matrix_log(y)

        torch.testing.assert_close(
            torch.matrix_exp(z),
            y.to(dtype=z.dtype),
            atol=1e-5,
            rtol=1e-5,
        )
