r"""Linear algebra utility functions."""

__all__ = [
    "pad",
    "scaled_norm",
    "geometric_mean",
    "spectral_norm",
]

import torch
from torch import Tensor

from signatures import signature

from .kernels import singular_triplet


@signature("(..., n) -> (..., n+k)")
def pad(
    x: Tensor,
    /,
    value: float,
    padding_size: int,
    *,
    dim: int = -1,
    prepend: bool = False,
) -> Tensor:
    r"""Pad a tensor with a constant value along a given dimension."""
    shape = list(x.shape)
    shape[dim] = padding_size
    z = torch.full(shape, value, dtype=x.dtype, device=x.device)

    if prepend:
        return torch.cat((z, x), dim=dim)
    return torch.cat((x, z), dim=dim)


@signature("(..., n) -> (...)")
def geometric_mean(
    x: Tensor,
    /,
    *,
    axis: int | list[int] | None = None,
    keepdim: bool = False,
) -> Tensor:
    r"""Geometric mean of a tensor."""
    if axis is None:
        dim = list(range(x.ndim))
    elif isinstance(axis, int):
        dim = [axis]
    else:
        dim = axis

    return x.log().nanmean(dim=dim, keepdim=keepdim).exp()


@signature("(..., n) -> (...)")
def scaled_norm(
    x: Tensor,
    /,
    *,
    p: float = 2.0,
    axis: int | list[int] | None = None,
    keepdim: bool = False,
) -> Tensor:
    r"""Shortcut for scaled norm."""
    # TODO: deal with nan values
    x = x.abs()

    if axis is None:
        dim = list(range(x.ndim))
    elif isinstance(axis, int):
        dim = [axis]
    else:
        dim = axis

    if p == torch.inf:
        return x.amax(dim=dim, keepdim=keepdim)
    if p == -torch.inf:
        return x.amin(dim=dim, keepdim=keepdim)
    if p == 0:
        return geometric_mean(x, axis=dim, keepdim=keepdim)

    # NOTE: preconditioning with x_max is not necessary, but it helps with numerical stability and prevents overflow
    x_max = x.abs().amax(dim=dim, keepdim=True)
    result = x_max * (x / x_max).pow(p).mean(dim=dim, keepdim=True).pow(1 / p)
    return result.squeeze(dim=dim * (1 - int(keepdim)))  # branchless
    # return x.pow(p).mean(dim=dim, keepdim=keepdim).pow(1 / p)


@signature("(m, n) -> ()")
def spectral_norm(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
    algorithm: str = "power",
) -> Tensor:
    r"""Compute the spectral norm of a matrix, which is its largest singular value.

    $$ ‖A‖₂ ≔ \sup_{x ≠ 0} ‖Ax‖₂ / ‖x‖₂ = σₘₐₓ(A) $$

    This is a shorthand for `singular_triplet(A, ...).sigma`. Use `singular_triplet` to get
    the singular vectors as well, for example to warm start the next call. The arguments are
    documented there.

    If the largest singular value is positive and simple, then the derivative is

    $$ ∂‖A‖₂/∂A = uvᵀ $$

    where $u$ and $v$ are the corresponding unit left and right singular vectors.
    Otherwise, $uvᵀ$ is one of several subgradients.

    References:
        - Spectral Normalization for Generative Adversarial Networks
          Takeru Miyato, Toshiki Kataoka, Masanori Koyama, and Yuichi Yoshida.
          International Conference on Learning Representations, 2018.
          <https://openreview.net/forum?id=B1QRgziT->
    """
    return singular_triplet(
        A,
        u0=u0,
        v0=v0,
        maxiter=maxiter,
        atol=atol,
        rtol=rtol,
        algorithm=algorithm,
    ).sigma
