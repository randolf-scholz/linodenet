r"""Fallback implementations of matrix functions via eigendecomposition."""

__all__ = [
    "matrix_log",
]

import torch
from torch import Tensor

from signatures import signature


@signature("(..., d, d) -> (..., d, d)")
def matrix_log(x: Tensor, /) -> Tensor:
    r"""Compute the principal matrix logarithm via eigendecomposition."""
    eigenvalues, V = torch.linalg.eig(x)
    log_evals = eigenvalues.log()
    # compute X = VDV⁻¹ ⟺ XV = VD
    return torch.linalg.solve(
        V,
        torch.einsum("...ij, ...j -> ...ij", V, log_evals),
        left=False,
    )
