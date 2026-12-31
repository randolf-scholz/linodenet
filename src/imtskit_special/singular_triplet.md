# The dominant singular triplet

Background for `singular_triplet`, implemented in `csrc/libimtskit_special/singular_triplet.cpp` and
`fallbacks/singular_triplet.py`, and its shorthand `spectral_norm`.

**Notation:** $A ∈ ℝ^{m×n}$ has singular values $σ₁ ≥ σ₂ ≥ … ≥ 0$. The vectors $u ∈ ℝᵐ$ and $v ∈ ℝⁿ$ always have unit
norm, and $ũ = Av$ and $ṽ = Aᵀu$ denote the unnormalized updates.

## Problem

By the Eckart–Young theorem, the best rank one approximation of $A$ is given by the dominant singular triplet. The
following problems are equivalent:

$$ \min_{σ≥0,u,v} ‖A - σuvᵀ‖² ⟺ \max_{u,v} uᵀAv \quad\text{s.t.}\quad ‖u‖ = ‖v‖ = 1 $$

This is a non-convex quadratically constrained quadratic program with the Lagrangian

$$ L(u,v,λ,μ) = uᵀAv - λ(‖u‖² - 1) - μ(‖v‖² - 1) $$

- **First order conditions:** $Av = σu$ and $Aᵀu = σv$ with $σ = 2λ = 2μ$. Every singular triplet satisfies them, not
  only the dominant one.
- **Second order condition:** $2aᵀAb - σ(‖a‖² + ‖b‖²) ≤ 0$ for all $a ⟂ u$ and $b ⟂ v$. It holds if and only if $σ$ is
  the largest singular value.

See also [question 4658991](https://math.stackexchange.com/questions/4658991) and
[question 4697688](https://math.stackexchange.com/questions/4697688) on Mathematics Stack Exchange.

## Power iteration

$$ u ← Av/‖Av‖ \qquad v ← Aᵀu/‖Aᵀu‖ $$

- **Only the initial $v$ matters,** since the first step overwrites $u$.
- **The updates must alternate.** Updating $u$ and $v$ simultaneously yields two independent sequences, one that only
  depends on the initial $u$ and one that only depends on the initial $v$. Their signs need not match.
- **The estimate is nonnegative.** After updating $v$, it holds that $σ = uᵀAv = ‖Aᵀu‖ ≥ 0$.
- **Convergence is linear.** Each iteration shrinks the error of the singular vectors by a factor of about $(σ₂/σ₁)²$,
  so it is slow if $σ₁$ and $σ₂$ are close.
- **It can miss the dominant triplet.** If the initial $v$ is orthogonal to the dominant right singular vector, then so
  are all iterates, up to rounding errors. For a random initial $v$, this happens with probability zero.

**Single rows and columns** need no iteration, since a single step is exact:

- If $m = 1$, then $u = ±1$ and $v = Aᵀu/‖A‖$, where the sign of $u$ is the sign of $Av$ for the initial $v$.
- If $n = 1$, then $v = ±1$ is the initial $v$ and $u = Av/‖A‖$.

## One-sided ascent

For a given $v$, the best $u$ is $Av/‖Av‖$. Eliminating $u$ like this leaves the problem $\max ‖Av‖$ over unit vectors $v$,
whose Riemannian gradient is $r = Aᵀu - σv$ with $σ = ‖Av‖$. Each iteration solves it exactly on a small subspace:

$$ v⁺ = \operatorname{argmax} ‖Ax‖ \quad\text{s.t.}\quad x ∈ \operatorname{span}\{v, r, v⁻\}, ‖x‖ = 1 $$

where $v⁻$ is the previous iterate. Given an orthonormal basis $V$ of the subspace, $v⁺ = Vc$, where $c$ is the dominant
eigenvector of the $3×3$ matrix $(AV)ᵀ(AV)$, computed in closed form by `principal_eigenvector3`. This is LOBPCG for
$AᵀA$ with block size 1 and no preconditioner.

- **It never does worse than a power iteration from the same $v$,** since that yields $Aᵀu/‖Aᵀu‖$, which is in the
  subspace. In terms of $v$, power iteration is a gradient step with the fixed step size $1/σ$.
- **The previous iterate is essential.** With it, the number of iterations typically grows like $1/√δ$ instead of $1/δ$ for
  small gaps $δ = 1 - σ₂/σ₁$.
- **It also needs two matrix-vector products per iteration,** $Aᵀu$ and $Ar$. The other columns of $AV$ are linear
  combinations of known products. They accumulate rounding errors, so they are recomputed before each convergence check.
- **The orientation matters.** Fewer iterations are needed if $v$ is the shorter vector, so for $m < n$ the iteration is
  applied to $Aᵀ$, with $u$ and $v$ swapped.
- **Both initial vectors matter.** The first search space is $\operatorname{span}\{v₀, Aᵀu₀\}$, which is already exact for
  single rows and columns.

It is selected by `algorithm="one_sided"`. The default is `algorithm="power"`.

## Normalization

$A$ is divided by its largest absolute entry before the iteration, so that the tolerances do not depend on its magnitude.

## Stopping criterion

The iteration stops once the residuals of the first order conditions are small, with $α$ = `atol` and $β$ = `rtol`:

$$ ‖Av - σu‖ < α + βσ \quad\text{and}\quad ‖Aᵀu - σv‖ < α + βσ $$

If both residuals are at most $r$, then $σ$ is within $r$ of *some* singular value of the normalized matrix. The criterion
cannot tell whether it is the largest one.

### Alternatives

These are not implemented.

**Difference of iterates.** Let $u' = Av/‖Av‖$. Dividing the first residual by $‖Av‖$ yields

$$ ‖u' - ⟨u,u'⟩u‖ < α/‖Av‖ + β⟨u,u'⟩ $$

Close to convergence $⟨u,u'⟩ ≈ 1$, which simplifies this to $‖u' - u‖ < α/‖Av‖ + β$.

**Distance of dyads.** The sign of $(u, v)$ is arbitrary, but the dyad $uvᵀ$ is not. For consecutive iterates $(σ,u,v)$ and
$(σ',u',v')$, let $c = ⟨u',u⟩⟨v',v⟩$. Then

$$ ‖u'v'ᵀ - uvᵀ‖² = 2(1-c) $$

So $‖u'v'ᵀ - uvᵀ‖ ≤ ξ$ is equivalent to $c ≥ 1 - ½ξ²$, which needs only a single tolerance. Including the singular value,

$$ ‖σ'u'v'ᵀ - σuvᵀ‖² = (σ'-σ)² + 2σ'σ(1-c) $$

## Derivatives

If $σ₁ > σ₂$, the vector-Jacobian products for outer gradients $ξ$, $gᵤ$ and $gᵥ$ of $σ$, $u$ and $v$ are

$$\begin{aligned}
    ξᵀ(∂σ/∂A) &= ξ⋅uvᵀ \\
    gᵤᵀ(∂u/∂A) + gᵥᵀ(∂v/∂A) &= pvᵀ + uqᵀ
\end{aligned}$$

where $p ⟂ u$ and $q ⟂ v$ solve the linear system

$$\begin{aligned}
    σp - Aq  &= (𝕀ₘ-uuᵀ)gᵤ \\
    σq - Aᵀp &= (𝕀ₙ-vvᵀ)gᵥ
\end{aligned}$$

Dividing by $σ$ and substituting $B = A/σ$, $ϕ = (𝕀ₘ-uuᵀ)gᵤ/σ$ and $ψ = (𝕀ₙ-vvᵀ)gᵥ/σ$ yields $p = Bq + ϕ$ and
$q = Bᵀp + ψ$. Eliminating $p$ leaves a single $n×n$ system:

$$ (𝕀ₙ + vvᵀ - BᵀB)q = ψ + Bᵀϕ $$

- **The term $vvᵀ$ makes the system regular.** Without it, $v$ would be in the kernel, since $BᵀBv = v$. It does not change
  the solution, since $q ⟂ v$.
- **If $m < n$,** eliminating $q$ instead gives the $m×m$ system $(𝕀ₘ + uuᵀ - BBᵀ)p = ϕ + Bψ$, so the system always has
  size $\min(m, n)$.
- **Forming $BᵀB$ does not square the condition number,** because the matrix is shifted. Its eigenvalues are $1$ and
  $1 - (σᵢ/σ₁)²$ for $i ≥ 2$, so the condition number is at most $σ₁²/(σ₁²-σ₂²)$. Small singular values of $A$ are harmless,
  and only the gap between $σ₁$ and $σ₂$ matters. Solving for $p$ and $q$ jointly, regularized by $σuuᵀ$ and $σvvᵀ$, has the
  larger condition number $3σ₁/(σ₁-σ₂)$.

Special cases:

- **If only $σ$ is used,** no linear system needs to be solved.
- **If $σ₁ = σ₂$,** the singular vectors are not differentiable and the system is singular. $uvᵀ$ is still a subgradient of
  $σ₁$.
- **If $A = 0$,** the derivatives of $u$ and $v$ are defined as zero, and $uvᵀ$ is used as the subgradient of $σ₁$.

## Discontinuity at repeated singular values

The dyad $uvᵀ$ of the dominant triplet is continuous wherever $σ₁ > σ₂$, but not where $σ₁ = σ₂$. Consider

$$ A = \begin{bmatrix} 1 & 0 \\ 0 & 1+ε \end{bmatrix} \qquad B = \begin{bmatrix} 1 & ε \\ ε & 1 \end{bmatrix} $$

For $ε > 0$, both have $σ₁ = 1+ε$, and both converge to $𝕀₂$ as $ε → 0$. But their dominant dyads are constant and different:

$$ \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix} \quad\text{and}\quad \frac{1}{2}\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} $$

At $𝕀₂$ itself, every unit vector $u$ gives a dominant dyad $uuᵀ$. $A$ and $B$ can still be connected by a path along which the
dyad is continuous, by rotating the singular vectors while keeping $σ₁ > σ₂$.

## Ideas

**Cheaper convergence check.** Directly after updating $v$, the second residual $Aᵀu - σv$ vanishes by construction, because
$σ = ‖Aᵀu‖$. Checking the first residual is enough, which saves one matrix-vector product per check.
