r"""Fallback implementations of linear algebra routines."""

__all__ = [
    "State",
    "spectral_norm",
    "spectral_norm_native",
]

from typing import NamedTuple

import torch
from torch import Tensor
from torch.linalg import vector_norm

from imtskit_special.interfaces import DEFAULT_SPECTRAL_NORM_MAXITER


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
    # fmt: off
    # Note: must alternate, computing both grad_u and grad_v simultaneously would be incorrect.
    # Note: unroll 8 iteration since convergence check is expensive
    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖

    grad_u = A.mv(v)  # gᵤ ← Av
    u = grad_u / vector_norm(grad_u)  # u ← gᵤ/‖gᵤ‖
    grad_v = A.mT.mv(u)  # gᵥ ← Aᵀu
    v = grad_v / vector_norm(grad_v)  # v ← gᵥ/‖gᵥ‖
    # fmt: on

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


@torch.no_grad()
def _spectral_norm_forward_impl(
    A: Tensor,
    u0: Tensor,
    v0: Tensor,
    maxiter: int,
    atol: float,
    rtol: float,
    /,
) -> tuple[Tensor, Tensor, Tensor]:
    budget = torch.as_tensor(maxiter, device=A.device, dtype=torch.int32)
    atol_t = torch.as_tensor(atol, device=A.device, dtype=A.dtype)
    rtol_t = torch.as_tensor(rtol, device=A.device, dtype=A.dtype)
    grad_u = torch.empty_like(u0)
    grad_v = torch.empty_like(v0)

    initial_state = State(budget, u0, v0, grad_u, grad_v, A, atol_t, rtol_t)
    final_state = torch.while_loop(_cond_fn, _body_fn, (initial_state,))

    _, u, v, _, _, _, _, _ = final_state
    sigma: Tensor = torch.einsum("ij, i, j ->", A, u, v)

    return sigma, u, v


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
    maxiter = DEFAULT_SPECTRAL_NORM_MAXITER[A.dtype] if maxiter is None else maxiter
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
    _, u, v = _spectral_norm_forward_impl(A.detach(), u, v, maxiter, atol, rtol)
    return torch.einsum("ij, i, j ->", A, u, v)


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
