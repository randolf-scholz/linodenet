r"""Fallback implementations of singular triplet and spectral norm routines.

The math behind this module is explained in `imtskit_special/singular_triplet.md`.
"""

__all__ = [
    "SingularTripletSolution",
    "singular_triplet",
]

import warnings
from collections.abc import Callable, Mapping
from typing import Final, NamedTuple

import torch
from torch import Tensor
from torch.linalg import vecdot, vector_norm

from imtskit_special._export import _exportable
from imtskit_special.interfaces import POWER_MAXITER, SingularTripletResult

from .linalg import principal_eigenvector3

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
        V: The columns are the current $v$ and the previous search direction.
        AV: The matrix product of $A$ and `V`.
    """

    budget: Tensor  # Integer[]
    converged: Tensor  # Bool[]
    V: Tensor  # Float[n, 2]
    AV: Tensor  # Float[m, 2]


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
    r"""Orthonormalize `x` against the columns of `Q`, or return 0 if nothing is left."""
    x = x - Q.mv(Q.mT.mv(x))
    norm = vector_norm(x)
    x = x - Q.mv(Q.mT.mv(x))
    new_norm = vector_norm(x)
    # If the second pass still removes a lot, then x only consists of rounding errors.
    # Normalizing it would yield a vector that is not orthogonal to Q.
    keep = (new_norm > 0.5 * norm) & (new_norm > 0)
    return x / torch.where(keep, new_norm, torch.inf)


def _rayleigh_ritz(V: Tensor, AV: Tensor, /) -> tuple[Tensor, Tensor]:
    r"""Maximize $‖Ax‖$ over all unit vectors $x$ in the span of the three columns of $V$.

    The columns of $V$ must be orthonormal, except that the last two may be zero.

    Returns the new $V$ and $AV$. The columns of the new $V$ are the maximizer $x$ and
    the first column of the old $V$, orthonormalized against $x$.
    """
    # Normalize AV first, since its squared entries can overflow in half precision.
    AV_unit = AV / vector_norm(AV)
    # Note: Half precision is too coarse for the eigenvector and needs more iterations.
    gram = (AV_unit.mT @ AV_unit).to(torch.promote_types(V.dtype, torch.float32))
    a = principal_eigenvector3(gram)
    # The sign of an eigenvector is arbitrary. Pick a₁ ≥ 0, so that v never flips.
    a = a * torch.ones_like(a[0]).copysign(a[0])
    # With s = √(a₂² + a₃²), orthonormalizing e₁ against a yields (s, -a₁a₂/s, -a₁a₃/s).
    # Computing it like this avoids cancellation if a ≈ e₁.
    s = vector_norm(a[1:])
    p = torch.cat([s.unsqueeze(0), -a[0] * a[1:] / torch.where(s > 0, s, 1.0)])
    C = torch.column_stack([a, p]).to(V.dtype)
    return V @ C, AV @ C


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

    $$ v⁺ ∈ \opn{span}\{v, Aᵀu, v⁻\} \qquad u = Av/‖Av‖ $$

    where $v⁻$ is the previous iterate. The first search space is
    $\opn{span}\{v₀, Aᵀu₀\}$, so both starting vectors are used. This is LOBPCG
    with block size 1 and no preconditioner, applied to $AᵀA$. Like a power iteration, a
    step needs two matrix-vector products, but far fewer steps are needed if the largest
    singular values are close.

    If $m < n$, this is applied to $Aᵀ$ instead, since fewer steps are needed if $v$ is the
    shorter vector.

    The convergence criterion is the same as in `_power_iter`.

    The starting vectors `u0` and `v0` need not be normalized, and are not modified.

    Note:
        This is not differentiable, `_SingularTriplet` implements the derivative.
    """
    if A.shape[0] < A.shape[1]:
        solution = _one_sided_iter(A.mT, v0, u0, maxiter, atol, rtol)
        # The signs follow u₀ now, but they should follow v₀, regardless of the shape.
        sign = torch.ones_like(solution.sigma).copysign(torch.dot(solution.u, v0))
        return solution._replace(  # ruff: ignore[SLF001]
            u=sign * solution.v, v=sign * solution.u
        )

    def cond_fn(state: OneSidedState, /) -> Tensor:
        return (state.budget > 0) & ~state.converged

    def body_fn(state: OneSidedState, /) -> OneSidedState:
        V = state.V
        AV = state.AV
        for _ in range(INNER_LOOP_COUNT):
            sigma = vector_norm(AV[:, 0])
            u = AV[:, 0] / sigma  # u ← Av/‖Av‖
            w = _orthonormalize(A_scaled.mT.mv(u), V)
            # Only the last column is new, the other products are already known.
            V, AV = _rayleigh_ritz(
                torch.column_stack([V, w]),
                torch.column_stack([AV, A_scaled.mv(w)]),
            )

        # Remove the rounding errors that accumulated in V and AV. Without this, the
        #   iteration can stall in single precision.
        v = V[:, 0] / vector_norm(V[:, 0])
        V = torch.column_stack([v, _orthonormalize(V[:, 1], v.unsqueeze(1))])
        AV = A_scaled @ V

        # Note: Av = σu holds by construction, so there is only one residual to check.
        sigma = vector_norm(AV[:, 0])
        grad_v = A_scaled.mT.mv(AV[:, 0] / sigma)  # gᵥ ← Aᵀu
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

    # Pick the best start in span{v₀, Aᵀu₀}. There is no third direction yet.
    p0 = _orthonormalize(A_scaled.mT.mv(u0), v0.unsqueeze(1))
    # Note: If A = 0, this yields NaNs, which are replaced by u₀ and v₀ at the end.
    V = torch.column_stack([v0, p0, torch.zeros_like(v0)])
    V, AV = _rayleigh_ritz(V, A_scaled @ V)

    # Convergence is only checked once per block of iterations.
    budget = torch.as_tensor(
        max(1, maxiter // INNER_LOOP_COUNT), device=A.device, dtype=torch.int32
    )
    is_exact = A.shape[0] == 1 or A.shape[1] == 1  # the start is already optimal.
    converged = torch.ones_like(is_zero) if is_exact else is_zero
    final_state = OneSidedState(budget=budget, converged=converged, V=V, AV=AV)
    if not is_exact:
        final_state = torch.while_loop(cond_fn, body_fn, (final_state,))

    v = final_state.V[:, 0]
    Av = final_state.AV[:, 0]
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
    atol: float = 1e-8,
    rtol: float = 1e-5,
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
        For `algorithm="one_sided"`, `maxiter` can be chosen based on $n$, the smaller
        dimension of $A$, and the relative tolerance $ρ$. Let $δ = 1 - σᵢ/σ₁$ be the
        relative gap between the largest singular value $σ₁$ and any strictly smaller one
        $σᵢ < σ₁$. Repetitions of $σ₁$ do not count: if $σ₁ = σ₂ > σ₃$, then the smallest
        gap is $1 - σ₃/σ₁$.

        For a random start, the error in the direction of the singular vector of $σᵢ$ is
        about $\sqrt{4n}⋅ℯ^{-k\sqrt{8δ}}$ after $k$ iterations, and contributes $2δ$ times
        as much to the relative residual. The number of iterations until this is below $ρ$
        is largest for $δ = ¼ℯ²ρ/√n$, which gives an estimate that does not depend
        on the actual singular values:

        $$ k ≈ \sqrt{\frac{2√n}{ℯ²ρ}} $$

        This is a heuristic for the worst case. Most matrices need far fewer iterations.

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
