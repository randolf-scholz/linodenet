r"""Fallback implementations of singular triplet and spectral norm routines."""

__all__ = [
    "State",
    "singular_triplet",
    "singular_triplet_native",
    "spectral_norm",
    "spectral_norm_native",
]

import warnings
from typing import Final, NamedTuple

import torch
from torch import Tensor
from torch.linalg import vecdot, vector_norm

from imtskit_special.interfaces import POWER_MAXITER

from ._export import _exportable

INNER_LOOP_COUNT: Final[int] = 8
r"""Number of power iterations between two convergence checks."""


class State(NamedTuple):
    r"""The iteration state of the spectral norm."""

    budget: Tensor
    u: Tensor
    v: Tensor
    g_u: Tensor
    g_v: Tensor
    A: Tensor
    atol: Tensor
    rtol: Tensor


def _cond_fn(state: State, /) -> Tensor:
    budget, u, v, _, _, A, atol, rtol = state

    # Note: important to get fresh grad_u and grad_v.
    #   for the termination check we use the simultaneous gradients.
    grad_u: Tensor
    grad_u = A.mv(v)  # gᵤ ← Av
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu

    scale = torch.maximum(vector_norm(grad_u), vector_norm(grad_v))
    tol = rtol * scale + atol

    sigma_u = torch.dot(grad_u, u)  # σᵤ ← ⟨u∣gᵤ⟩
    sigma_v = torch.dot(grad_v, v)  # σᵥ ← ⟨v∣gᵥ⟩
    grad_u = grad_u.addcmul(sigma_u, u, value=-1.0)  # gᵤ ← gᵤ - σᵤu
    grad_v = grad_v.addcmul(sigma_v, v, value=-1.0)  # gᵥ ← gᵥ - σᵥv

    left_converged = vector_norm(grad_u) < tol
    right_converged = vector_norm(grad_v) < tol
    converged = (left_converged & right_converged).all()
    sigmas_nonnegative = (sigma_u >= 0).all() & (sigma_v >= 0).all()

    # note: we must check sigma sign because it is possible u and v are
    #   initialized such that Av=-σu and Aᵀu=-σv
    return (budget > 0) & (~converged | ~sigmas_nonnegative)


def _body_fn(state: State, /) -> State:
    budget, u, v, grad_u, grad_v, A, atol, rtol = state
    # Note: must alternate, computing both grad_u and grad_v simultaneously would be incorrect.
    # Note: perform multiple iterations, since the convergence check is expensive.
    for _ in range(INNER_LOOP_COUNT):
        grad_u = A.mv(v)  # gᵤ ← Av
        u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
        grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
        v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    return State(
        budget - 1,
        u,
        v,
        grad_u,
        grad_v,
        A.clone(),
        atol.clone(),
        rtol.clone(),
    )


def _power_iter(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    maxiter: int,
    atol: float,
    rtol: float,
    /,
) -> tuple[Tensor, Tensor, Tensor]:
    with torch.no_grad():
        # Normalize A, so that the tolerances do not depend on its magnitude.
        scale = A.abs().max()
        A_scaled = A / torch.where(scale == 0, 1.0, scale)

        # Convergence is only checked once per block of iterations.
        budget = max(1, maxiter // INNER_LOOP_COUNT)
        initial_state = State(
            budget=torch.as_tensor(budget, device=A.device, dtype=torch.int32),
            u=u0,
            v=v0,
            g_u=torch.empty_like(u0),
            g_v=torch.empty_like(v0),
            A=A_scaled,
            atol=torch.as_tensor(atol, device=A.device, dtype=A.dtype),
            rtol=torch.as_tensor(rtol, device=A.device, dtype=A.dtype),
        )
        final_state = torch.while_loop(_cond_fn, _body_fn, (initial_state,))

    u = final_state.u
    v = final_state.v
    # Use the original A with gradient tracking, so that ∂σ/∂A = uvᵀ.
    sigma: Tensor = torch.einsum("ij, i, j ->", A, u, v)

    return sigma, u, v


def _singular_vectors_vjp(
    A: Tensor, sigma: Tensor, u: Tensor, v: Tensor, g_u: Tensor, g_v: Tensor
) -> Tensor:
    r"""Compute the VJP of the singular vectors with respect to $A$.

    Solves the linear system

    $$\begin{aligned}
        σ(𝕀ₘ + uuᵀ)p - Aq  &= gᵤ \\
        σ(𝕀ₙ + vvᵀ)q - Aᵀp &= gᵥ
    \end{aligned}$$

    The rank one terms make it regular if $σ$ is a simple singular value. They only
    affect the components of $p$ along $u$ and $q$ along $v$, which are projected out.

    Note:
        For repeated largest singular values the derivative does not exist, and the
        result may be non-finite. At $A = 0$ the derivative is defined as zero.
    """
    m, n = A.shape
    is_zero = sigma == 0
    sigma = torch.where(is_zero, 1.0, sigma)
    k_u = sigma * (torch.eye(m, dtype=A.dtype, device=A.device) + torch.outer(u, u))
    k_v = sigma * (torch.eye(n, dtype=A.dtype, device=A.device) + torch.outer(v, v))
    k_mat = torch.cat(
        (torch.cat((k_u, -A), dim=1), torch.cat((-A.mT, k_v), dim=1)), dim=0
    )
    c_vec = torch.where(is_zero, 0.0, torch.cat((g_u, g_v), dim=0))

    x = torch.linalg.solve_ex(k_mat, c_vec).result
    p = x[:m]
    q = x[m:]

    g_u_out = torch.outer(p - vecdot(u, p) * u, v)
    g_v_out = torch.outer(u, q - vecdot(v, q) * v)
    return g_u_out + g_v_out


def _singular_triplet_impl(
    A: Tensor, u0: Tensor, v0: Tensor, maxiter: int, atol: float, rtol: float, /
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute the dominant singular triplet via power iteration.

    Note:
        Warnings and errors that depend on the result are skipped in compiled code.
    """
    sigma, u, v = _power_iter(A, u0, v0, maxiter, atol, rtol)

    if not torch.compiler.is_compiling() and (scale := A.abs().max()) != 0:
        # Report the number of iterations that `_power_iter` actually allows.
        maxiter = max(1, maxiter // INNER_LOOP_COUNT) * INNER_LOOP_COUNT
        shape = list(A.shape)
        tols = (A.new_tensor(atol), A.new_tensor(rtol))
        # Check convergence on the normalized matrix, same as `_power_iter`.
        if _cond_fn(State(A.new_ones(()), u, v, u, v, A / scale, *tols)):
            warnings.warn(
                f"No convergence in {maxiter} iterations for input of shape {shape}",
                stacklevel=2,
            )
        if not (sigma.isfinite() & (sigma > 0)):
            raise RuntimeError(
                f"Computation resulted in invalid singular value σ={sigma.item():g}"
                f" for input of shape {shape}."
                " Try increasing the number of iterations or the tolerance."
                f" Currently {maxiter=}, atol={atol:g}, rtol={rtol:g}."
            )

    return sigma, u, v


class _SingularTriplet(torch.autograd.Function):
    r"""Compute the dominant singular triplet via power iteration."""

    @staticmethod
    @torch.no_grad()
    def forward(
        A: Tensor, u0: Tensor, v0: Tensor, maxiter: int, atol: float, rtol: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        return _singular_triplet_impl(A, u0, v0, maxiter, atol, rtol)

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.set_materialize_grads(False)  # skip the linear solve if only σ is used.
        ctx.save_for_backward(inputs[0], *output)  # A, σ, u, v

    @staticmethod
    def backward(
        ctx, *outer: Tensor | None
    ) -> tuple[Tensor | None, None, None, None, None, None]:
        A, sigma, u, v = ctx.saved_tensors
        g_sigma, g_u, g_v = outer

        grad = None if g_sigma is None else g_sigma * torch.outer(u, v)
        if g_u is not None or g_v is not None:
            g_u = torch.zeros_like(u) if g_u is None else g_u
            g_v = torch.zeros_like(v) if g_v is None else g_v
            g_vectors = _singular_vectors_vjp(A, sigma, u, v, g_u, g_v)
            grad = g_vectors if grad is None else grad + g_vectors
        return grad, None, None, None, None, None


def _singular_triplet_meta(
    A: Tensor, u0: Tensor, v0: Tensor, _maxiter: int, _atol: float, _rtol: float
) -> tuple[Tensor, Tensor, Tensor]:
    return A.new_empty(()), torch.empty_like(u0), torch.empty_like(v0)


_singular_triplet_dispatch = _exportable(_SingularTriplet, _singular_triplet_meta)


def singular_triplet(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute the dominant singular triplet of a matrix.

    Note:
        `maxiter` is the maximum number of power iterations. It must be positive and is
        rounded down to a multiple of `INNER_LOOP_COUNT`, but at least one such block
        is always allowed, since convergence is only checked once per block.
    """
    maxiter = maxiter if maxiter is not None else POWER_MAXITER[A.dtype]
    # Keep these checks and messages in sync with `check_singular_triplet_args` in C++.
    if A.ndim != 2:
        raise TypeError("Input must be a 2D matrix.")
    if not A.is_floating_point():
        raise TypeError("Input must be a floating point tensor.")
    if u0 is not None and (u0.ndim != 1 or u0.shape[0] != A.shape[0]):
        raise TypeError("u0 must have shape (M,).")
    if u0 is not None and u0.dtype != A.dtype:
        raise TypeError("u0 must have the same dtype as A.")
    if v0 is not None and (v0.ndim != 1 or v0.shape[0] != A.shape[1]):
        raise TypeError("v0 must have shape (N,).")
    if v0 is not None and v0.dtype != A.dtype:
        raise TypeError("v0 must have the same dtype as A.")
    if maxiter <= 0:
        raise ValueError(f"maxiter must be a positive integer, got {maxiter=}")
    if atol <= 0:
        raise ValueError("atol must be a positive number.")
    if rtol <= 0:
        raise ValueError("rtol must be a positive number.")
    u = (
        u0.detach().clone()
        if u0 is not None
        else torch.randn(A.shape[-2], dtype=A.dtype, device=A.device)
    )
    v = (
        v0.detach().clone()
        if v0 is not None
        else torch.randn(A.shape[-1], dtype=A.dtype, device=A.device)
    )
    u = u / vector_norm(u, dim=-1, keepdims=True)
    v = v / vector_norm(v, dim=-1, keepdims=True)
    return _singular_triplet_dispatch(A, u, v, maxiter, atol, rtol)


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


def spectral_norm(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> Tensor:
    r"""Compute the spectral norm of a matrix by power iteration.

    The spectral norm $‖A‖₂ ≔ \sup_{x ≠ 0} ‖Ax‖₂ / ‖x‖₂$ is equal to
    $σₘₐₓ(A) = √(λₘₐₓ(AᵀA))$, the largest singular value of $A$.

    For a simple, positive largest singular value, the derivative is

    $$ ∂‖A‖₂/∂A = uvᵀ $$

    where $u$ and $v$ are the corresponding unit left and right singular vectors.
    At repeated largest singular values, this gradient is not unique.

    Note:
        `maxiter` is the maximum number of power iterations. It must be positive and is
        rounded down to a multiple of `INNER_LOOP_COUNT`, but at least one such block
        is always allowed, since convergence is only checked once per block.

    Note:
        The iteration runs without gradient tracking. Differentiating $σ = uᵀAv$ with
        $u$ and $v$ held constant yields exactly $uvᵀ$, so no custom backward is needed.
        This matters for `torch.export`, which inlines the forward pass of a
        `torch.autograd.Function` and discards its custom backward.

    References:
        - Spectral Normalization for Generative Adversarial Networks
          Takeru Miyato, Toshiki Kataoka, Masanori Koyama, and Yuichi Yoshida.
          International Conference on Learning Representations, 2018.
          <https://openreview.net/forum?id=B1QRgziT->
    """
    maxiter = maxiter if maxiter is not None else POWER_MAXITER[A.dtype]
    if maxiter <= 0:
        raise ValueError(f"maxiter must be a positive integer, got {maxiter=}")
    u = (
        u0.detach().clone()
        if u0 is not None
        else torch.randn(A.shape[-2], dtype=A.dtype, device=A.device)
    )
    v = (
        v0.detach().clone()
        if v0 is not None
        else torch.randn(A.shape[-1], dtype=A.dtype, device=A.device)
    )
    u = u / vector_norm(u, dim=-1, keepdims=True)
    v = v / vector_norm(v, dim=-1, keepdims=True)
    sigma, _, _ = _power_iter(A, u, v, maxiter, atol, rtol)
    return sigma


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
