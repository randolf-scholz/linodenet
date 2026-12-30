r"""Linear algebra utility functions."""

__all__ = [
    "geometric_mean",
    "pad",
    "principal_eigenvector3",
    "scaled_norm",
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
    of its eigenspace is returned (for $A = c𝕀$, a canonical basis vector up to rounding).

    Note: Derivation
        **Normalization.** Shifting and scaling $A$ does not change its eigenvectors. With
        $q = \operatorname{tr}(A)/3$ and $p = ‖A - q𝕀‖_F/√6$, the matrix $B = (A - q𝕀)/p$
        satisfies $\operatorname{tr}(B) = 0$ and $\operatorname{tr}(B²) = 6$. Therefore, its
        characteristic polynomial only depends on $\det(B)$:

        $$ \det(x𝕀 - B) = x³ - 3x - \det(B) $$

        **Eigenvalues.** Substituting $x = 2\cos θ$ turns this into $2\cos(3θ) - \det(B)$.
        Since all eigenvalues are real, $|\det(B)| ≤ 2$, and they are

        $$ 2\cos(θ + 2πk/3) \qq{with} θ = \arccos(\det(B)/2)/3, \quad k = 0, 1, 2 $$

        **Isolated eigenvalue.** If $\det(B) ≥ 0$, then $θ ≤ π/6$, so the largest eigenvalue
        $λ = 2\cos θ$ is in $[√3, 2]$. The other two, $μ₁$ and $μ₂$, are at least $√3$ below it,
        but can be arbitrarily close to each other. If $\det(B) < 0$, the same holds for
        $-B$, so the smallest eigenvalue of $B$ is the isolated one. Let $S = B$ if
        $\det(B) ≥ 0$, else $S = -B$, and let $w$ be the unit eigenvector of $S$ for
        $λ = 2\cos(\arccos(|\det(B)|/2)/3)$.

        **Isolated eigenvector.** The eigenvalues of $S - λ𝕀$ are $0$, $μ₁ - λ$ and $μ₂ - λ$,
        hence its adjugate has rank one:

        $$ \adj(S - λ𝕀) = g⋅wwᵀ \qq{with} g = (λ - μ₁)(λ - μ₂) = 3(λ² - 1) ∈ [6, 9] $$

        Its rows are the cross products of the rows of $S - λ𝕀$. The row with the largest
        diagonal entry has norm $g|wₖ| ≥ g/√3$, so normalizing it to get $w$ is always safe.

        **Remaining eigenvectors.** If $\det(B) ≥ 0$, the result is $w$. Otherwise, $w$ belongs to the
        smallest eigenvalue $-λ$ of $B$, and the result is orthogonal to it. Let $u, v$ be an
        orthonormal basis of the complement of $w$. As $\tr(B) = 0$, the
        restriction of $B$ to it has trace $λ$:

        $$ \bmat{ a & b \\ b & λ - a } \qq{with} a = uᵀBu, \quad b = vᵀBu $$

        Its dominant eigenvector is $(\cos θ, \sin θ)$ with $θ = \op{atan2}(2b, 2a - λ)/2$,
        so the result is $\cos(θ)u + \sin(θ)v$. This is well-defined even if the two largest
        eigenvalues are equal, when any unit vector in the span of $u$ and $v$ is a solution.

        This is the noniterative algorithm of Eberly, except that the $2×2$ problem is solved
        with `atan2` instead of case distinctions. There are no data-dependent branches, so
        it does not synchronize with the GPU.

    Note:
        The derivative only exists if the largest eigenvalue is simple. For $A = c𝕀$, the
        gradient is not finite.

    References:
        - A Robust Eigensolver for 3 × 3 Symmetric Matrices, Section 5.
          David Eberly.
          Geometric Tools, 2021.
          <https://www.geometrictools.com/Documentation/RobustEigenSymmetric3x3.pdf>
        - A robust algorithm for finding the eigenvalues and eigenvectors of 3×3 symmetric matrices
          W. M. Scherzinger and C. R. Dohrmann.
          Computer Methods in Applied Mechanics and Engineering, 2008.
          <https://www.sciencedirect.com/science/article/abs/pii/S0045782508001436>
        - Efficient numerical diagonalization of hermitian 3x3 matrices
          Joachim Kopp.
          International Journal of Modern Physics C, 2008.
          <https://arxiv.org/abs/physics/0610206>
    """
    I = torch.eye(3, dtype=A.dtype, device=A.device)
    tiny = torch.finfo(A.dtype).tiny  # avoids 0/0

    # Remove the mean eigenvalue, so that tr(B) = 0.
    B = A - A.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * I

    # Normalize such that tr(B²) = 6. Since tr(B) = 0, the characteristic polynomial
    # becomes x³ - 3x - det(B).
    # Rescale to max|B| = 1 first to avoid overflow in vector_norm
    B = B / B.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(tiny)
    p = vector_norm(B, dim=(-2, -1), keepdim=True) / 6**0.5
    B = B / p.clamp_min(tiny)

    # The most isolated eigenvalue is the largest if det(B)≥0, else the smallest.
    # Flip the sign in the latter case, so that it is always the largest one of S.
    b0, b1, b2 = B.unbind(-2)
    detB = vecdot(b0, cross(b1, b2))  # unlike `torch.linalg.det`, this can be fused.
    flip = detB < 0
    S = torch.where(flip[..., None, None], -B, B)
    λ = 2 * torch.cos(torch.acos((0.5 * detB).abs().clamp(max=1.0)) / 3.0)  # in [√3, 2]

    # Cross products of the rows of M = S - λ*I give adj(M) = g⋅wwᵀ with g∈[6, 9].
    # Its largest row has norm ≥ g/√3, so the normalization is always safe.
    M = S - λ[..., None, None] * I
    C = cross(M.roll(-1, dims=-2), M.roll(-2, dims=-2))
    # Note: Without `keepdim`, I[k] would synchronize with the GPU if A is not batched.
    k = C.diagonal(dim1=-2, dim2=-1).argmax(-1, keepdim=True)
    w = vecdot(C, I[k])  # C⋅eₖ, which is row k, since C is symmetric.
    w = w / vector_norm(w, dim=-1, keepdim=True)

    # Orthonormal basis (u, v) of the complement of w.
    k = w.abs().argmin(-1, keepdim=True)
    u = cross(w, I[k].squeeze(-2))
    u = u / vector_norm(u, dim=-1, keepdim=True)
    v = cross(w, u)

    # If flipped, B w = -λ⋅w, and the answer is the top eigenvector of B restricted
    # to span(u, v), i.e. of [[a, b], [b, λ - a]] (the trace is λ as tr(B) = 0).
    Bu = vecdot(B, u[..., None, :])  # unlike `B @ u`, this can be fused.
    a = vecdot(u, Bu)
    b = vecdot(v, Bu)
    θ = 0.5 * torch.atan2(2 * b, 2 * a - λ)[..., None]
    x = torch.cos(θ) * u + torch.sin(θ) * v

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
