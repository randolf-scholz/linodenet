r"""Linear algebra utility functions."""

__all__ = [
    "pad",
    "scaled_norm",
    "geometric_mean",
    "spectral_norm",
]

import torch
from torch import Tensor
from torch.linalg import cross, vecdot, vector_norm

from signatures import signature

from .kernels import singular_triplet


def principal_eigenvector3(A: Tensor, /) -> Tensor:  # [..., 3, 3] -> [..., 3]
    r"""Unit eigenvector for the largest eigenvalue of a real symmetric 3×3 matrix.

    The sign is arbitrary. If the largest eigenvalue is repeated, some unit vector
    of its eigenspace is returned (for A = c*I, a canonical basis vector).
    """
    I = torch.eye(3, dtype=A.dtype, device=A.device)
    tiny = torch.finfo(A.dtype).tiny  # avoids 0/0

    # Remove the scalar part and rescale to max|B| = 1. Afterwards B = 0 iff A = c*I.
    B = A - A[..., :1, :1] * I
    scale = B.abs().amax(dim=(-2, -1), keepdim=True)
    B = B / scale.clamp_min(tiny)

    # Normalize such that tr(B) = 0 and tr(B^2) = 6. The characteristic polynomial
    # becomes x^3 - 3x - 2r with r = det(B) / 2.
    B = B - B.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * I
    p = vector_norm(B, dim=(-2, -1), keepdim=True) / 6**0.5
    B = B / p.clamp_min(tiny)

    # The most isolated eigenvalue is the largest if r >= 0, else the smallest.
    # Flip the sign in the latter case, so that it is always the largest one of S.
    b0, b1, b2 = B.unbind(-2)
    r = vecdot(b0, cross(b1, b2)) / 2
    flip = r < 0
    S = torch.where(flip[..., None, None], -B, B)
    lam = 2 * torch.cos(torch.acos(r.abs().clamp(max=1)) / 3)  # in [sqrt(3), 2]

    # Cross products of the rows of M = S - lam*I give adj(M) = g * w w^T with g in [6, 9].
    # Its largest row has norm >= g / sqrt(3), so the normalization is always safe.
    M = S - lam[..., None, None] * I
    C = cross(M.roll(-1, dims=-2), M.roll(-2, dims=-2))
    k = C.diagonal(dim1=-2, dim2=-1).argmax(-1)
    w = C.take_along_dim(k[..., None, None], dim=-2).squeeze(-2)
    w = w / vector_norm(w, dim=-1, keepdim=True)

    # Orthonormal basis (u, v) of the complement of w.
    # Note: Indexing I instead would synchronize with the GPU if A is not batched.
    k = w.abs().argmin(-1, keepdim=True)
    u = cross(w, torch.zeros_like(w).scatter(-1, k, 1.0))
    u = u / vector_norm(u, dim=-1, keepdim=True)
    v = cross(w, u)

    # If flipped, B w = -lam w, and the answer is the top eigenvector of B restricted
    # to span(u, v), i.e. of [[a, b], [b, lam - a]] (the trace is lam as tr(B) = 0).
    Bu = vecdot(B, u[..., None, :])  # unlike `B @ u`, this can be fused.
    a = vecdot(u, Bu)
    b = vecdot(v, Bu)
    theta = torch.atan2(2 * b, 2 * a - lam)[..., None] / 2
    x = torch.cos(theta) * u + torch.sin(theta) * v

    return torch.where(flip[..., None], x, w)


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
