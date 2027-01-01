r"""Implementations of special nonlinear functions."""

__all__ = [
    "hard_bend",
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


@signature("[(...)] -> (...)")
def inverse_softplus(x: Tensor, /) -> Tensor:
    r"""Compute the inverse of `torch.nn.functional.softplus`.

    This uses the stable identity

    $$ \softplus⁻¹(x) = x + \log(1 - e⁻ˣ) $$

    which avoids the overflow in $\log(\opn{expm1}(x))$ for large $x$.

    Args:
        x: Input tensor. Positive values are in the inverse's domain.

    Returns:
        Tensor with the same shape as `x`.
        Zero yields $-∞$ as a limiting value, and negative inputs yield NaN.
    """
    return x + (-torch.expm1(-x)).log()
