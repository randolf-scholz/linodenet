r"""Fallback implementations of singular triplet and spectral norm routines.

The math behind this module is explained in `imtskit_special/singular_triplet.md`.
"""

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


class State(NamedTuple):
    r"""The loop state of `_power_iter`."""

    budget: Tensor
    r"""The number of remaining blocks of iterations."""
    converged: Tensor
    r"""Whether the last block of iterations reached the tolerance."""
    u: Tensor
    r"""The current estimate of the left singular vector."""
    v: Tensor
    r"""The current estimate of the right singular vector."""


def _power_iter(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    maxiter: int,
    atol: float,
    rtol: float,
    /,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Compute the dominant singular triplet via power iteration.

    Alternates $u ← Av/‖Av‖$ and $v ← Aᵀu/‖Aᵀu‖$ until both residuals are small:

    $$ \max(‖Av - σu‖, ‖Aᵀu - σv‖) < α + β⋅\max(‖Av‖, ‖Aᵀu‖) $$

    where $α$ is `atol`, $β$ is `rtol` and $A$ is normalized by its largest absolute entry.
    Only $σ$ is differentiable, $u$ and $v$ are treated as constants.

    If $A$ is a single row or column, a single step is exact, so there is no iteration.

    Note:
        The starting vectors `u0` and `v0` must be normalized.

    Note:
        Warnings and errors that depend on the result are skipped in compiled code.
    """
    INNER_LOOP_COUNT: Final[int] = 8

    # Note: `cond_fn` and `body_fn` are closures, since `torch.while_loop` requires copying
    #   everything that is part of the state, including A, in each call of `body_fn`.
    def cond_fn(state: State, /) -> Tensor:
        return (state.budget > 0) & ~state.converged

    def body_fn(state: State, /) -> State:
        u = state.u
        v = state.v
        # Note: The updates must alternate. Simultaneous updates would yield two independent
        #   sequences for u and v, whose signs need not match.
        # Note: Perform multiple iterations, since the convergence check is expensive.
        for _ in range(INNER_LOOP_COUNT):
            grad_u = A_scaled.mv(v)  # gᵤ ← Av
            u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
            grad_v = A_scaled.mT.mv(u)  # gᵥ ← Aᵀu
            v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

        # Note: The convergence check needs both gradients at the current u and v.
        grad_u = A_scaled.mv(v)  # gᵤ ← Av
        grad_v = A_scaled.mT.mv(u)  # gᵥ ← Aᵀu
        scale_uv = torch.maximum(vector_norm(grad_u), vector_norm(grad_v))
        tol = rtol_t * scale_uv + atol_t

        sigma_u = torch.dot(grad_u, u)  # σᵤ ← ⟨u∣gᵤ⟩
        sigma_v = torch.dot(grad_v, v)  # σᵥ ← ⟨v∣gᵥ⟩
        grad_u = grad_u.addcmul(sigma_u, u, value=-1.0)  # gᵤ ← gᵤ - σᵤu
        grad_v = grad_v.addcmul(sigma_v, v, value=-1.0)  # gᵥ ← gᵥ - σᵥv

        # Note: After a full iteration, σ = ⟨u∣Av⟩ = ‖Aᵀu‖ ≥ 0 up to rounding errors, so the
        #   sign checks are only a safeguard.
        converged = (
            (vector_norm(grad_u) < tol)
            & (vector_norm(grad_v) < tol)
            & (sigma_u >= 0)
            & (sigma_v >= 0)
        )
        return State(state.budget - 1, converged, u, v)

    with torch.no_grad():
        # Normalize A, so that the tolerances do not depend on its magnitude.
        scale = A.abs().max()
        is_zero = scale == 0
        A_scaled = A / torch.where(is_zero, 1.0, scale)

        # Note: `torch.while_loop` cannot capture floats that are symbolic when compiling.
        atol_t = torch.as_tensor(atol, device=A.device, dtype=A.dtype)
        rtol_t = torch.as_tensor(rtol, device=A.device, dtype=A.dtype)

        # Convergence is only checked once per block of iterations.
        budget = max(1, maxiter // INNER_LOOP_COUNT)
        initial_state = State(
            budget=torch.as_tensor(budget, device=A.device, dtype=torch.int32),
            converged=is_zero,  # iterating on A = 0 would yield NaNs.
            u=u0,
            v=v0,
        )

        # Note: Besides being faster, the special cases avoid that Inductor takes very long
        #   to compile the loop for 1×1 matrices.
        match A.shape:
            case [1, _]:  # u = ±1 and v = Aᵀu/‖A‖
                sign = torch.ones_like(u0).copysign(A_scaled.mv(v0))
                row = A_scaled.mT.mv(sign)
                final_state = State(
                    budget=initial_state.budget,
                    converged=torch.ones_like(is_zero),
                    u=torch.where(is_zero, u0, sign),
                    v=torch.where(is_zero, v0, row / vector_norm(row)),
                )
            case [_, 1]:  # v = ±1 and u = Av/‖A‖
                col = A_scaled.mv(v0)
                final_state = State(
                    budget=initial_state.budget,
                    converged=torch.ones_like(is_zero),
                    u=torch.where(is_zero, u0, col / vector_norm(col)),
                    v=v0.clone(),  # a custom backward cannot save an input returned as output.
                )
            case _:
                final_state = torch.while_loop(cond_fn, body_fn, (initial_state,))

    # Use the original A with gradient tracking, so that ∂σ/∂A = uvᵀ.
    sigma: Tensor = torch.einsum("ij, i, j ->", A, final_state.u, final_state.v)

    if not torch.compiler.is_compiling():
        if not final_state.converged:
            warnings.warn(
                f"No convergence in {budget * INNER_LOOP_COUNT} iterations"
                f" for input of shape {list(A.shape)}",
                stacklevel=2,
            )
        if not (sigma.isfinite() & (sigma >= 0)):
            raise RuntimeError(
                f"Computation resulted in invalid singular value σ={sigma.item():g}"
                f" for input of shape {list(A.shape)}."
                " Try increasing the number of iterations or the tolerance."
                f" Currently {maxiter=}, atol={atol:g}, rtol={rtol:g}."
            )

    return sigma, final_state.u, final_state.v


def _singular_vectors_vjp(
    A: Tensor, sigma: Tensor, u: Tensor, v: Tensor, g_u: Tensor, g_v: Tensor
) -> Tensor:
    r"""Compute the VJP of the singular vectors with respect to $A$.

    The result is $pvᵀ + uqᵀ$, where $p ⟂ u$ and $q ⟂ v$ solve the linear system

    $$\begin{aligned}
        σp - Aq  &= (𝕀ₘ - uuᵀ)gᵤ \\
        σq - Aᵀp &= (𝕀ₙ - vvᵀ)gᵥ
    \end{aligned}$$

    Eliminating one of the unknowns leaves a single system of size $\min(m, n)$.

    Note:
        For repeated largest singular values the derivative does not exist, and the
        result may be non-finite. At $A = 0$ the derivative is defined as zero.
    """
    m, n = A.shape
    is_zero = sigma == 0
    sigma = torch.where(is_zero, 1.0, sigma)
    # Divide the system by σ. With B = A/σ, ϕ = (𝕀ₘ-uuᵀ)gᵤ/σ and ψ = (𝕀ₙ-vvᵀ)gᵥ/σ, it becomes
    #   p - Bq = ϕ  and  q - Bᵀp = ψ
    # This avoids σ², which can overflow or underflow.
    B = A / sigma
    phi = torch.where(is_zero, 0.0, (g_u - vecdot(u, g_u) * u) / sigma)
    psi = torch.where(is_zero, 0.0, (g_v - vecdot(v, g_v) * v) / sigma)

    # Eliminate the larger unknown. The remaining matrix is singular, since BBᵀu = u and
    #   BᵀBv = v. Adding uuᵀ or vvᵀ makes it regular if σ is a simple singular value, and
    #   does not change the solution, since p ⟂ u and q ⟂ v.
    if m < n:
        # Insert q = Bᵀp + ψ into the first equation: (𝕀ₘ - BBᵀ)p = ϕ + Bψ
        k_mat = (
            torch.eye(m, dtype=A.dtype, device=A.device) + torch.outer(u, u) - B @ B.mT
        )
        p = torch.linalg.solve_ex(k_mat, phi + B.mv(psi)).result
        q = B.mT.mv(p) + psi
    else:
        # Insert p = Bq + ϕ into the second equation: (𝕀ₙ - BᵀB)q = ψ + Bᵀϕ
        k_mat = (
            torch.eye(n, dtype=A.dtype, device=A.device) + torch.outer(v, v) - B.mT @ B
        )
        q = torch.linalg.solve_ex(k_mat, psi + B.mT.mv(phi)).result
        p = B.mv(q) + phi

    # Project again, since u and v are only accurate up to the tolerance.
    g_u_out = torch.outer(p - vecdot(u, p) * u, v)
    g_v_out = torch.outer(u, q - vecdot(v, q) * v)
    return g_u_out + g_v_out


class _SingularTriplet(torch.autograd.Function):
    r"""Compute the dominant singular triplet via power iteration."""

    @staticmethod
    @torch.no_grad()
    def forward(
        A: Tensor, u0: Tensor, v0: Tensor, maxiter: int, atol: float, rtol: float
    ) -> tuple[Tensor, Tensor, Tensor]:
        return _power_iter(A, u0, v0, maxiter, atol, rtol)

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


def _parse_args(
    A: Tensor,
    /,
    *,
    u0: Tensor | None,
    v0: Tensor | None,
    maxiter: int | None,
    atol: float,
    rtol: float,
) -> tuple[Tensor, Tensor, Tensor, int, float, float]:
    r"""Validate the arguments, fill in defaults and normalize the starting vectors.

    Note:
        Must be called outside of `_SingularTriplet`, since `torch.export` skips its
        forward pass, and tracing must record the random number generation.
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

    m, n = A.shape
    u = (
        u0.detach()
        if u0 is not None
        else torch.randn(m, dtype=A.dtype, device=A.device)
    )
    v = (
        v0.detach()
        if v0 is not None
        else torch.randn(n, dtype=A.dtype, device=A.device)
    )
    return A, u / vector_norm(u), v / vector_norm(v), maxiter, atol, rtol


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
    If the largest singular value is repeated or zero, then $uvᵀ$ is one of several
    subgradients.

    Args:
        A: The input matrix of shape `(m, n)`.
        u0: The initial left vector of shape `(m,)`. Only used if $A = 0$, since the first
            step overwrites it. If `None`, it is sampled randomly.
        v0: The initial right vector of shape `(n,)`. Must not be orthogonal to the dominant
            right singular vector, otherwise the iteration may silently converge to another
            singular triplet. If `None`, it is sampled randomly.
        maxiter: The maximum number of power iterations. It is rounded down to a multiple
            of 8, but at least 8 iterations are always allowed, since convergence is only
            checked every 8 iterations. If `None`, a default based on the dtype is used.
        atol: The absolute tolerance, relative to the largest absolute entry of $A$.
        rtol: The relative tolerance.

    Returns:
        The spectral norm of $A$ as a scalar tensor.

    Raises:
        TypeError: If the shape or dtype of `A`, `u0` or `v0` is invalid.
        ValueError: If `maxiter`, `atol` or `rtol` is not positive.
        RuntimeError: If the result is not finite. Skipped in compiled code, like the
            warning if the iteration does not converge.

    Note:
        The iteration converges slowly if the two largest singular values are close.

    References:
        - Spectral Normalization for Generative Adversarial Networks
          Takeru Miyato, Toshiki Kataoka, Masanori Koyama, and Yuichi Yoshida.
          International Conference on Learning Representations, 2018.
          <https://openreview.net/forum?id=B1QRgziT->
    """
    args = _parse_args(A, u0=u0, v0=v0, maxiter=maxiter, atol=atol, rtol=rtol)
    # Differentiating σ = uᵀAv with constant u and v yields exactly uvᵀ, so there is no need
    # for a custom backward, which `torch.export` would discard.
    sigma, _, _ = _power_iter(*args)
    return sigma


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
    r"""Compute the dominant singular triplet of a matrix by power iteration.

    The dominant singular triplet $(σ, u, v)$ consists of the largest singular value of $A$
    and the corresponding unit left and right singular vectors:

    $$ Av = σu \qquad Aᵀu = σv $$

    Args:
        A: The input matrix of shape `(m, n)`.
        u0: The initial left vector of shape `(m,)`. Only used if $A = 0$, since the first
            step overwrites it. If `None`, it is sampled randomly.
        v0: The initial right vector of shape `(n,)`. Must not be orthogonal to the dominant
            right singular vector, otherwise the iteration may silently converge to another
            singular triplet. If `None`, it is sampled randomly.
        maxiter: The maximum number of power iterations. It is rounded down to a multiple
            of 8, but at least 8 iterations are always allowed, since convergence is only
            checked every 8 iterations. If `None`, a default based on the dtype is used.
        atol: The absolute tolerance, relative to the largest absolute entry of $A$.
        rtol: The relative tolerance.

    Returns:
        The tuple $(σ, u, v)$, with shapes `()`, `(m,)` and `(n,)`.

    Raises:
        TypeError: If the shape or dtype of `A`, `u0` or `v0` is invalid.
        ValueError: If `maxiter`, `atol` or `rtol` is not positive.
        RuntimeError: If the result is not finite. Skipped in compiled code, like the
            warning if the iteration does not converge.

    Note:
        The vectors are only unique up to a common sign, since $(σ, -u, -v)$ is a singular
        triplet as well. Loss functions should be invariant under this change of sign.

    Note:
        The iteration converges slowly if the two largest singular values are close. If they
        are equal, then $u$ and $v$ are neither unique nor differentiable, and their
        gradients may be non-finite.

    Note:
        At $A = 0$, the function returns zero and the normalized starting vectors. The
        derivatives of $u$ and $v$ are defined as zero, and $uvᵀ$ is used as the subgradient
        of $σ$.
    """
    args = _parse_args(A, u0=u0, v0=v0, maxiter=maxiter, atol=atol, rtol=rtol)
    return _singular_triplet_dispatch(*args)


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
