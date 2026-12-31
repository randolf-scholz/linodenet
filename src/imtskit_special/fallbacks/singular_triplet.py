r"""Fallback implementations of singular triplet and spectral norm routines.

The math behind this module is explained in `imtskit_special/singular_triplet.md`.
"""

__all__ = [
    "SingularTripletSolution",
    "principal_eigenvector3",
    "singular_triplet",
]

import warnings
from collections.abc import Callable, Mapping
from typing import Final, NamedTuple

import torch
from torch import Tensor
from torch.linalg import cross, vecdot, vector_norm

from imtskit_special._export import _exportable
from imtskit_special.interfaces import POWER_MAXITER, SingularTripletResult

INNER_LOOP_COUNT: Final[int] = 8
r"""The number of iterations between two convergence checks."""


class SingularTripletSolution(NamedTuple):
    r"""Dominant singular triplet with diagnostic information.

    Attributes:
        sigma: The largest singular value.
        u: The left singular vector.
        v: The right singular vector.
        converged: Whether the iteration stopped within the tolerance.
        steps: The number of iterations.
        maxiter: The maximum number of iterations.
        atol: The absolute tolerance.
        rtol: The relative tolerance.
    """

    sigma: Tensor  # Float[]
    u: Tensor  # Float[m]
    v: Tensor  # Float[n]
    converged: Tensor  # Bool[]
    steps: Tensor  # Integer[]

    maxiter: Tensor  # Integer[]
    atol: Tensor  # Float[]
    rtol: Tensor  # Float[]

    def diagnose(self) -> None:
        r"""Warn if the iteration did not converge, and raise an error if $σ$ is invalid.

        Does nothing in compiled code, since reading the result waits for the GPU.
        """
        shape = (self.u.shape[-1], self.v.shape[-1])
        if torch.compiler.is_compiling():
            return
        if not self.converged:
            warnings.warn(
                f"No convergence in {int(self.steps)} iterations"
                f" for input of shape {list(shape)}",
                stacklevel=2,
            )
        if not (self.sigma.isfinite() & (self.sigma >= 0)):
            raise RuntimeError(
                f"Computation resulted in invalid singular value σ={self.sigma.item():g}"
                f" for input of shape {list(shape)}."
                " Try increasing the number of iterations or the tolerance."
                f" Currently maxiter={int(self.maxiter)}, atol={self.atol.item():g},"
                f" rtol={self.rtol.item():g}."
            )


class State(NamedTuple):
    r"""The loop state of `_power_iter`.

    Attributes:
        budget: The number of remaining blocks of iterations.
        converged: Whether the last block of iterations reached the tolerance.
        u: The current estimate of the left singular vector.
        v: The current estimate of the right singular vector.
    """

    budget: Tensor  # Integer[]
    converged: Tensor  # Bool[]
    u: Tensor  # Float[m]
    v: Tensor  # Float[n]


class OneSidedState(NamedTuple):
    r"""The loop state of `_one_sided_iter`.

    Attributes:
        budget: The number of remaining blocks of iterations.
        converged: Whether the last block of iterations reached the tolerance.
        V: The rows are the current $v$ and the previous search direction.
        AV: The products of $A$ with the rows of `V`.
    """

    budget: Tensor  # Integer[]
    converged: Tensor  # Bool[]
    V: Tensor  # Float[2, n]
    AV: Tensor  # Float[2, m]


def _power_iter(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    maxiter: int,
    atol: float,
    rtol: float,
    /,
) -> SingularTripletSolution:
    r"""Compute the dominant singular triplet via power iteration.

    Alternates $u ← Av/‖Av‖$ and $v ← Aᵀu/‖Aᵀu‖$ until both residuals are small:

    $$ \max(‖Av - σu‖, ‖Aᵀu - σv‖) < α + β⋅\max(‖Av‖, ‖Aᵀu‖) $$

    where $α$ is `atol`, $β$ is `rtol` and $A$ is normalized by its largest absolute entry.

    If $A$ is a single row or column, a single step is exact, so there is no iteration.

    The starting vectors `u0` and `v0` need not be normalized, and are not modified.

    Note:
        This is not differentiable, `_SingularTriplet` implements the derivative.
    """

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

    u0 = u0 / vector_norm(u0)
    v0 = v0 / vector_norm(v0)

    # Normalize A, so that the tolerances do not depend on its magnitude.
    scale = A.abs().max()
    is_zero = scale == 0
    A_scaled = A / torch.where(is_zero, 1.0, scale)

    # Note: `torch.while_loop` cannot capture floats that are symbolic when compiling.
    atol_t = torch.as_tensor(atol, device=A.device, dtype=A.dtype)
    rtol_t = torch.as_tensor(rtol, device=A.device, dtype=A.dtype)

    # Convergence is only checked once per block of iterations.
    budget = torch.as_tensor(
        max(1, maxiter // INNER_LOOP_COUNT), device=A.device, dtype=torch.int32
    )

    # Note: Besides being faster, the special cases avoid that Inductor takes very long
    #   to compile the loop for 1×1 matrices.
    match A.shape:
        case [1, _]:  # u = ±1 and v = Aᵀu/‖A‖
            sign = torch.ones_like(u0).copysign(A_scaled.mv(v0))
            row = A_scaled.mT.mv(sign)
            final_state = State(
                budget=budget,
                converged=torch.ones_like(is_zero),
                u=torch.where(is_zero, u0, sign),
                v=torch.where(is_zero, v0, row / vector_norm(row)),
            )
        case [_, 1]:  # v = ±1 and u = Av/‖A‖
            col = A_scaled.mv(v0)
            final_state = State(
                budget=budget,
                converged=torch.ones_like(is_zero),
                u=torch.where(is_zero, u0, col / vector_norm(col)),
                v=v0,
            )
        case _:
            # Note: Iterating on A = 0 would yield NaNs.
            initial_state = State(budget=budget, converged=is_zero, u=u0, v=v0)
            final_state = torch.while_loop(cond_fn, body_fn, (initial_state,))

    return SingularTripletSolution(
        sigma=torch.einsum("ij, i, j ->", A, final_state.u, final_state.v),
        u=final_state.u,
        v=final_state.v,
        converged=final_state.converged,
        steps=(budget - final_state.budget) * INNER_LOOP_COUNT,
        maxiter=torch.as_tensor(maxiter, device=A.device),
        atol=atol_t,
        rtol=rtol_t,
    )


def _orthonormalize(x: Tensor, Q: Tensor, /) -> Tensor:
    r"""Orthonormalize `x` against the rows of `Q`, or return 0 if nothing is left."""
    x = x - Q.mT.mv(Q.mv(x))
    norm = vector_norm(x)
    x = x - Q.mT.mv(Q.mv(x))
    new_norm = vector_norm(x)
    # If the second pass still removes a lot, then x only consists of rounding errors.
    # Normalizing it would yield a vector that is not orthogonal to Q.
    keep = (new_norm > 0.5 * norm) & (new_norm > 0)
    return x / torch.where(keep, new_norm, torch.inf)


def _rayleigh_ritz(V: Tensor, AV: Tensor, /) -> tuple[Tensor, Tensor]:
    r"""Maximize $‖Ax‖$ over all unit vectors $x$ in the span of the rows of $V$.

    Returns the new $V$ and $AV$. The rows of the new $V$ are the maximizer $x$ and the
    first row of the old $V$, orthonormalized against $x$.
    """
    # Normalize AV first, since its squared entries can overflow in half precision.
    AV_unit = AV / vector_norm(AV)
    # Note: `eigh` does not support half precision and raises its own error for NaNs. They
    #   are still in AV, so `diagnose` detects them.
    gram = (AV_unit @ AV_unit.mT).to(torch.float64).nan_to_num(nan=0.0)
    _, eigvecs = torch.linalg.eigh(gram)
    a = eigvecs[:, -1]  # the eigenvalues are in ascending order.
    # The sign of an eigenvector is arbitrary. Pick a₁ ≥ 0, so that v never flips.
    a = a * torch.ones_like(a[0]).copysign(a[0])
    # With s = √(a₂² + a₃²), orthonormalizing e₁ against a yields (s, -a₁a₂/s, -a₁a₃/s).
    # Computing it like this avoids cancellation if a ≈ e₁.
    s = vector_norm(a[1:])
    p = torch.cat([s.unsqueeze(0), -a[0] * a[1:] / torch.where(s > 0, s, 1.0)])
    coef = torch.stack([a, p]).to(V.dtype)
    return coef @ V, coef @ AV


def _one_sided_iter(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    maxiter: int,
    atol: float,
    rtol: float,
    /,
) -> SingularTripletSolution:
    r"""Compute the dominant singular triplet via locally optimal ascent in $v$.

    Always uses the best $u$ for the current $v$, and maximizes $‖Av‖$ over a subspace:

    $$ v⁺ ∈ \op{span}\{v, Aᵀu, v⁻\} \qquad u = Av/‖Av‖ $$

    where $v⁻$ is the previous iterate. The first search space is
    $\op{span}\{v₀, Aᵀu₀\}$, so both starting vectors are used. This is LOBPCG
    with block size 1 and no preconditioner, applied to $AᵀA$. Like a power iteration, a
    step needs two matrix-vector products, but far fewer steps are needed if the largest
    singular values are close.

    The convergence criterion is the same as in `_power_iter`.

    The starting vectors `u0` and `v0` need not be normalized, and are not modified.

    Note:
        This is not differentiable, `_SingularTriplet` implements the derivative.
    """

    def cond_fn(state: OneSidedState, /) -> Tensor:
        return (state.budget > 0) & ~state.converged

    def body_fn(state: OneSidedState, /) -> OneSidedState:
        V = state.V
        AV = state.AV
        for _ in range(INNER_LOOP_COUNT):
            sigma = vector_norm(AV[0])
            u = AV[0] / sigma  # u ← Av/‖Av‖
            w = _orthonormalize(A_scaled.mT.mv(u), V)
            # Only the last row is new, the other products are already known.
            V, AV = _rayleigh_ritz(
                torch.cat([V, w.unsqueeze(0)]),
                torch.cat([AV, A_scaled.mv(w).unsqueeze(0)]),
            )

        # Remove the rounding errors that accumulated in V and AV. Without this, the
        #   iteration can stall in single precision.
        v = V[0] / vector_norm(V[0])
        V = torch.stack([v, _orthonormalize(V[1], v.unsqueeze(0))])
        AV = V @ A_scaled.mT

        # Note: Av = σu holds by construction, so there is only one residual to check.
        sigma = vector_norm(AV[0])
        grad_v = A_scaled.mT.mv(AV[0] / sigma)  # gᵥ ← Aᵀu
        grad_v = grad_v - torch.dot(grad_v, v) * v
        converged = vector_norm(grad_v) < rtol_t * sigma + atol_t
        return OneSidedState(state.budget - 1, converged, V, AV)

    u0 = u0 / vector_norm(u0)
    v0 = v0 / vector_norm(v0)

    # Normalize A, so that the tolerances do not depend on its magnitude.
    scale = A.abs().max()
    is_zero = scale == 0
    A_scaled = A / torch.where(is_zero, 1.0, scale)

    # Note: `torch.while_loop` cannot capture floats that are symbolic when compiling.
    atol_t = torch.as_tensor(atol, device=A.device, dtype=A.dtype)
    rtol_t = torch.as_tensor(rtol, device=A.device, dtype=A.dtype)

    # Pick the best start in span{v₀, Aᵀu₀}.
    V = torch.stack([v0, _orthonormalize(A_scaled.mT.mv(u0), v0.unsqueeze(0))])
    V, AV = _rayleigh_ritz(V, V @ A_scaled.mT)

    # Convergence is only checked once per block of iterations.
    budget = torch.as_tensor(
        max(1, maxiter // INNER_LOOP_COUNT), device=A.device, dtype=torch.int32
    )
    is_exact = A.shape[0] == 1 or A.shape[1] == 1  # the start is already optimal.
    converged = torch.ones_like(is_zero) if is_exact else is_zero
    final_state = OneSidedState(budget=budget, converged=converged, V=V, AV=AV)
    if not is_exact:
        final_state = torch.while_loop(cond_fn, body_fn, (final_state,))

    v = final_state.V[0]
    Av = final_state.AV[0]
    u = torch.where(is_zero, u0, Av / vector_norm(Av))
    v = torch.where(is_zero, v0, v / vector_norm(v))
    return SingularTripletSolution(
        sigma=torch.einsum("ij, i, j ->", A, u, v),
        u=u,
        v=v,
        converged=final_state.converged,
        steps=(budget - final_state.budget) * INNER_LOOP_COUNT,
        maxiter=torch.as_tensor(maxiter, device=A.device),
        atol=atol_t,
        rtol=rtol_t,
    )


ALGORITHMS: Final[
    Mapping[
        str,
        Callable[[Tensor, Tensor, Tensor, int, float, float], SingularTripletSolution],
    ]
] = {
    "power": _power_iter,
    "one_sided": _one_sided_iter,
}
r"""The available algorithms for `singular_triplet` and `spectral_norm`."""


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
    r"""Compute the dominant singular triplet with a custom backward."""

    @staticmethod
    @torch.no_grad()
    def forward(
        A: Tensor,
        u0: Tensor,
        v0: Tensor,
        maxiter: int,
        atol: float,
        rtol: float,
        algorithm: str,
    ) -> tuple[Tensor, Tensor, Tensor]:
        solution = ALGORITHMS[algorithm](A, u0, v0, maxiter, atol, rtol)
        solution.diagnose()
        return solution.sigma, solution.u, solution.v

    @staticmethod
    def setup_context(ctx, inputs, output) -> None:
        ctx.set_materialize_grads(False)  # skip the linear solve if only σ is used.
        ctx.save_for_backward(inputs[0], *output)  # A, σ, u, v

    @staticmethod
    def backward(
        ctx, *outer: Tensor | None
    ) -> tuple[Tensor | None, None, None, None, None, None, None]:
        A, sigma, u, v = ctx.saved_tensors
        g_sigma, g_u, g_v = outer

        grad = None if g_sigma is None else g_sigma * torch.outer(u, v)
        if g_u is not None or g_v is not None:
            g_u = torch.zeros_like(u) if g_u is None else g_u
            g_v = torch.zeros_like(v) if g_v is None else g_v
            g_vectors = _singular_vectors_vjp(A, sigma, u, v, g_u, g_v)
            grad = g_vectors if grad is None else grad + g_vectors
        return grad, None, None, None, None, None, None


def _singular_triplet_meta(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    _maxiter: int,
    _atol: float,
    _rtol: float,
    _algorithm: str,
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
    algorithm: str,
) -> tuple[Tensor, Tensor, Tensor, int, float, float, str]:
    r"""Validate the arguments, fill in defaults and sample missing starting vectors.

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
    if algorithm not in ALGORITHMS:
        raise ValueError(
            f"algorithm must be 'power' or 'one_sided', got algorithm='{algorithm}'"
        )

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
    return A, u, v, maxiter, atol, rtol, algorithm


def singular_triplet(
    A: Tensor,
    /,
    *,
    u0: Tensor | None = None,
    v0: Tensor | None = None,
    maxiter: int | None = None,
    atol: float = 1e-6,
    rtol: float = 1e-6,
    algorithm: str = "power",
) -> SingularTripletResult:
    r"""Compute the dominant singular triplet of a matrix iteratively.

    The dominant singular triplet $(σ, u, v)$ consists of the largest singular value of $A$
    and the corresponding unit left and right singular vectors:

    $$ Av = σu \qquad Aᵀu = σv $$

    Args:
        A: The input matrix of shape `(m, n)`.
        u0: The initial left vector of shape `(m,)`. The power iteration only uses it
            if $A = 0$, since the first step overwrites it. If `None`, it is sampled
            randomly.
        v0: The initial right vector of shape `(n,)`. Must not be orthogonal to the dominant
            right singular vector, otherwise the iteration may silently converge to another
            singular triplet. If `None`, it is sampled randomly.
        maxiter: The maximum number of iterations. It is rounded down to a multiple
            of 8, but at least 8 iterations are always allowed, since convergence is only
            checked every 8 iterations. If `None`, a default based on the dtype is used.
        atol: The absolute tolerance, relative to the largest absolute entry of $A$.
        rtol: The relative tolerance.
        algorithm: Either `"power"` for the power iteration, or `"one_sided"` for a locally
            optimal ascent. The latter needs far fewer iterations if the two largest
            singular values are close, but each iteration has a larger overhead.

    Returns:
        The named tuple $(σ, u, v)$, with shapes `()`, `(m,)` and `(n,)`.

    Raises:
        TypeError: If the shape or dtype of `A`, `u0` or `v0` is invalid.
        ValueError: If `maxiter`, `atol` or `rtol` is not positive, or if `algorithm` is
            unknown.
        RuntimeError: If the result is not finite. Skipped in compiled code, like the
            warning if the iteration does not converge.

    Note:
        The vectors are only unique up to a common sign, since $(σ, -u, -v)$ is a singular
        triplet as well. Loss functions should be invariant under this change of sign.

    Note:
        The power iteration converges slowly if the two largest singular values are close. If they
        are equal, then $u$ and $v$ are neither unique nor differentiable, and their
        gradients may be non-finite.

    Note:
        At $A = 0$, the function returns zero and the normalized starting vectors. The
        derivatives of $u$ and $v$ are defined as zero, and $uvᵀ$ is used as the subgradient
        of $σ$.
    """
    args = _parse_args(
        A, u0=u0, v0=v0, maxiter=maxiter, atol=atol, rtol=rtol, algorithm=algorithm
    )
    sigma, u, v = _singular_triplet_dispatch(*args)
    return SingularTripletResult(sigma, u, v)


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
