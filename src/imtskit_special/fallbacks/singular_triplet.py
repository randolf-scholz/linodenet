r"""Fallback implementations of singular triplet routines."""

__all__ = [
    "singular_triplet",
    "singular_triplet_native",
]

import warnings

import torch
from torch import Tensor
from torch.linalg import vecdot, vector_norm

from imtskit_special.interfaces import POWER_MAXITER

from ._export import _exportable
from .spectral_norm import (
    INNER_LOOP_COUNT,
    State,
    _cond_fn,
    _spectral_norm_forward_impl,
)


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
    A: Tensor, u0: Tensor, v0: Tensor, budget: int, atol: float, rtol: float, /
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute the dominant singular triplet via power iteration.

    Note:
        Warnings and errors that depend on the result are skipped in compiled code.
    """
    # Normalize A, so that the tolerances do not depend on its magnitude.
    scale = A.abs().max()
    A = A / torch.where(scale == 0, 1.0, scale)
    sigma, u, v = _spectral_norm_forward_impl(A, u0, v0, budget, atol, rtol)
    sigma = scale * sigma

    if not torch.compiler.is_compiling() and scale != 0:
        maxiter = budget * INNER_LOOP_COUNT
        shape = list(A.shape)
        tols = (A.new_tensor(atol), A.new_tensor(rtol))
        if _cond_fn(State(A.new_ones(()), u, v, u, v, A, *tols)):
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
        A: Tensor, u0: Tensor, v0: Tensor, budget: int, atol: float, rtol: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        return _singular_triplet_impl(A, u0, v0, budget, atol, rtol)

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
    A: Tensor, u0: Tensor, v0: Tensor, _budget: int, _atol: float, _rtol: float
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
    budget = max(1, maxiter // INNER_LOOP_COUNT)
    return _singular_triplet_dispatch(A, u, v, budget, atol, rtol)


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
