r"""Implementations of special nonlinear functions."""

__all__ = [
    "hard_bend",
    "hard_contract",
    "hard_expand",
    "inverse_softplus",
]

import math

import torch
from torch import Tensor

from signatures import signature


@signature("[(...), (), (), ()] -> (...)")
def hard_bend(
    x: Tensor,
    /,
    a: Tensor | float = math.e**2,
    c: Tensor | float = 2.0,
    m: Tensor | float = 1.0,
) -> Tensor:
    r"""Apply a continuous piecewise linear activation with three regions.

    $$
    f(x, a, c, m) = \begin{cases}
        m̃x+|c| &  (a-m̃)x  >  |c|   \\
        ax     & |(a-m̃)x| ≤  |c|   \\
        m̃x-|c| &  (a-m̃)x  < -|c|
    \end{cases}
    $$

    Here, $m̃$ is $|m|$ with the sign of $a$. The middle region has slope $a$,
    and the outer regions have slope $m̃$ and offsets $±|c|$.

    For $a ≠ m̃$, the transitions occur at $x⁎ = ±c/(a-m̃)$.
    When $a = m̃$, the function is the linear map $x ↦ ax$.

    Args:
        x: The input tensor to be activated.
        a: The slope of the middle region. Defaults to $ℯ²$.
        c: The offset of the parallel lines, defaults to 2.0.
        m: The slope of the outer regions, defaults to 1.0.

    Note: Inversion formula
        For $a > 0$ and $m > 0$, the function is invertible:

        $$ y = f(x, a, c, m) ⟺ x = f(y, 1/a, c/m, 1/m) $$

    Note:
        An optimal transport from $N(0,1)$ to $½N(μ, σ²) + ½N(-μ, σ²)$
        can be approximated by $f(x, σℯ^{½μ²/σ²}, μ, σ)$ for $μ ≥ 0$ and $σ > 0$.

        The optimal transport from $½N(μ, σ²) + ½N(-μ, σ²)$ to $N(0,1)$
        can be approximated by $f(x, σ⁻¹ℯ^{−½μ²/σ²}, μ/σ, 1/σ)$.
    """
    a = torch.as_tensor(a, dtype=x.dtype, device=x.device)
    m = torch.as_tensor(m, dtype=x.dtype, device=x.device)
    c = torch.as_tensor(c, dtype=x.dtype, device=x.device)
    c_abs = c.abs()
    m = torch.copysign(m, a)
    z = (a - m) * x
    return torch.where(
        z.abs() <= c_abs,
        a * x,
        (m * x + z.sign() * c_abs),
    )


@signature("[(...), (), ()] -> (...)")
def hard_expand(x: Tensor, a: Tensor | float = 1.0, c: Tensor | float = 1.0) -> Tensor:
    r"""Apply the hard expand activation function.

    $$
    f(x, a, c) = \begin{cases}
        x+c  &  (a-1)x  >  c   \\
        ax   & |(a-1)x| ≤  c   \\
        x-c  &  (a-1)x  < -c
    \end{cases}
    $$

    For $a > 1$, the transitions occur at $x⁎ = ±c/(a-1)$.
    When $a = 1$, the function is the identity.

    Args:
        x: The input tensor to be activated.
        a: The slope of the middle region. Must satisfy $a ≥ 1$.
        c: The offset of the parallel lines. Must satisfy $c > 0$.

    Note:
        For $a ≥ 1$ and $c > 0$, this is the special case `hard_bend(x, a, c, 1)`.
        `hard_expand(x, a, c)` is the inverse of `hard_contract(x, 1/a, c)`.
        `hard_expand` is a piecewise linear approximation of `gaussian_to_bimodal`.
    """
    return torch.where((a - 1) * x.abs() <= c, a * x, x + x.sign() * c)


@signature("[(...), (), ()] -> (...)")
def hard_contract(x: Tensor, a: Tensor | float = 1, c: Tensor | float = 1) -> Tensor:
    r"""Apply the hard contract activation, the inverse of hard expand.

    $$
    f(x, a, c) = \begin{cases}
        x-c &   (1-a)x  >  c   \\
        ax  &  |(1-a)x| ≤  c   \\
        x+c &   (1-a)x  < -c
    \end{cases}
    $$

    For $0 < a < 1$, the transitions occur at $x⁎ = ±c/(1-a)$.
    When $a = 1$, the function is the identity.

    Args:
        x: The input tensor to be activated.
        a: The slope of the middle region. Must satisfy $0 < a ≤ 1$ for invertibility.
        c: The offset of the parallel lines. Must satisfy $c > 0$.

    Note:
        For $0 < a ≤ 1$ and $c > 0$, this is the special case `hard_bend(x, a, c, 1)`.
        `hard_contract(x, a, c)` is the inverse of `hard_expand(x, 1/a, c)`.
        `hard_contract` is a piecewise linear approximation of `bimodal_to_gaussian`.
    """
    return torch.where((1 - a) * x.abs() <= c, a * x, x - x.sign() * c)


@signature("[(...)] -> (...)")
def inverse_softplus(x: Tensor, /) -> Tensor:
    r"""Compute the inverse of `torch.nn.functional.softplus`.

    This uses the stable identity

    $$ \softplus⁻¹(x) = x + \log(1 - e⁻ˣ) $$

    which avoids the overflow in $\log(\op{expm1}(x))$ for large $x$.

    Args:
        x: Input tensor. Positive values are in the inverse's domain.

    Returns:
        Tensor with the same shape as `x`.
        Zero yields $-∞$ as a limiting value, and negative inputs yield NaN.
    """
    return x + (-torch.expm1(-x)).log()
