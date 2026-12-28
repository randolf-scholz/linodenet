#include "spectral_norm.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <cstdint>   // int64_t
#include <tuple>     // std::tuple

#include "singular_triplet.h"

// import someLib as sl      ⟶  namespace sl = someLib;
// from someLib import func  ⟶  using someLib::func;
// from someLib import *     ⟶  using namespace someLib;
using torch::Tensor;

namespace imtskit_special {
/*
 * NOTE: discontinuity of singular vectors.
 *
 * A = [[1, 0], [0, 1+ε]]
 * Then σ₁ = 1, σ₂ = 1+ε;
 * right singular vectors are [1, 0] and [0, 1]
 * left singular vectors are [1, 0] and [0, 1]
 * singular dyads are [1, 0]⊗[1, 0]= [[1,0],[0,0]] and [0, 1]⊗[0, 1]= [[0,0],[0,1]]
 *
 * B = [[1, ε],[ε,1]]
 * Then σ₁ = 1+ε, σ₂ = 1-ε;
 * right singular vectors are [1, 1] and [1, -1] (un-normalized)
 * left singular vectors are [1, 1] and [1, -1] (un-normalized)
 * singular dyads are [1, 1]⊗[1, 1]= [[1,1],[1,1]] and [1, -1]⊗[1, -1]= [[1,-1],[-1,1]]
 *
 * Therefore, the singular dyads are discontinuous in the matrix entries.
 * This happens when singular values are repeated.
 * Since every path from A to B requires a singular value to be repeated, this is a general problem.
 * However, there should be "good" paths, that, in a path connected sense deform the singular dyads.
 * Case in point: when A is the identity matrix, then **every** vector is a singular vector.
 **/


/** @brief Spectral norm of a matrix.
 *
 * Formalizing as a optimization problem:
 * By Eckard-Young Theorem: min_{u,v} ‖A - σuvᵀ‖² s.t. ‖u‖₂ = ‖v‖₂ = 1
 * Equivalently: max_{u,v} ⟨A∣uvᵀ⟩ s.t. ‖u‖₂ = ‖v‖₂ = 1
 *
 * This is a non-convex QCQP, in standard form:
 * max_{(u,v)}  ½ [u, v]ᵀ [[0, A], [Aᵀ, 0]] [u, v]
 * s.t. [u, v]ᵀ [[𝕀ₘ, 0], [0, 0]] [u, v] - 1 =0
 * and  [u, v]ᵀ [[0, 0], [0, 𝕀ₙ]] [u, v] - 1 =0
 *
 * @ref https://math.stackexchange.com/questions/4658991
 * @ref https://math.stackexchange.com/questions/4697688
 *
 * Lagrangian: L(u,v,λ,μ) = uᵀAv - λ(uᵀu - 1) - μ(vᵀv - 1)
 * KKT conditions: ∇L = 0 ⟺ A v - 2λu = 0 ⟺ [-2λ𝕀ₘ, A    ] [u] = [0]
 *                          Aᵀu - 2μv = 0   [Aᵀ   , -2μ𝕀ₙ] [v] = [0]
 *
 * Second order conditions:  sᵀ∇²Ls ≥ 0 uf ∇hᵀs = 0
 * ∇hᵀ = [2uᵀ, 2vᵀ]
 * ∇²L =  [-2λ𝕀ₘ, A    ]
 *        [Aᵀ   , -2μ𝕀ₙ]
 *
 * NOTE: the gradient is linear, and the problem is a quadratic optimization problem!
 * in particular, the problem can be solved by a single Newton step!
 *
 * Equality constrained optimization problem:
 * The first order convergence criterion is ‖Av-σu‖₂ = 0 and ‖Aᵀu-σv‖₂ = 0
 * Plugging in the iteration, we get ‖u' - σũ‖ = 0 and ‖v' - σṽ‖ = 0 (tilde indicates normalized vector)
 * secondly we can estimate σ in each iteration via one of the 3 formulas
 * (1) σ = uᵀAv  (2) σᵤ = ũᵀu'  (3) σᵥ = ṽᵀv'
 * Plugging these into the equations we get
 * ‖u' -  u'ᵀ ũᵀũ‖
 * Error estimate: Note that
 * ‖Av - σu‖ = ‖σ̃ũ - σu‖ = ‖σ̃ũ - σũ + σũ -σu‖ ≤ ‖σ̃ũ - σũ‖ + ‖σũ -σu‖ = (σ̃ - σ) + σ‖ũ - u‖
 *
 * @note (Stopping criterion):
 *     The standard stopping criterion for a non-negative smooth function is
 *     ‖∇f(x)‖ ≤ α + β⋅f(x)
 *
 *     Here, we factorize into two parts for u and v respectively:
 *
 *     ‖∇ᵤf(u,v)‖ ≤ α + β⋅f(u,v) and ‖∇ᵥf(u,v)‖ ≤ α + β⋅f(u,v)
 *
 *     iff
 *
 *     ‖Av - σu‖ ≤ α + β⋅σ and ‖Aᵀu - σv‖ ≤ α + β⋅σ
 *
 *     iff, using ũ = Av and ṽ=Aᵀu, u'= ũ/‖ũ‖ and v'=  ṽ/‖ṽ‖ and σ = ⟨u'∣u⟩ = ⟨v'∣v⟩
 *
 *     ‖ũ - σu‖ ≤ α + β⋅σ and ‖ṽ - σv‖ ≤ α + β⋅σ
 *
 * @note (Alt. stopping criterion):
 *     Plugging in the definition of ũ and σ, and dividing by ‖ũ‖ yields, using u'=  ũ/‖ũ‖
 *
 *     ‖u'-⟨u∣u'⟩u‖ ≤ α/‖ũ‖ + β ⟨u∣u'⟩
 *
 *     close to convergence, ⟨u∣u'⟩ ≈ 1, giving the stopping criterion
 *
 *     ‖u'-u‖ ≤ α/‖ũ‖ + β
 *
 *     Assuming ‖ũ‖>1, we can the first term. Squaring gives the final criterion:i
 *
 *     ‖u'-u‖² ≤ β²
 *
 * @note: positiveness of the result
 * given u = Av/‖Av‖ and v' = Aᵀu/‖Aᵀu‖ = Aᵀ(Av/‖Av‖)/‖Aᵀ(Av/‖Av‖)‖ = AᵀAv/‖AᵀAv‖
 * then uᵀAv' = (Av/‖Av‖)ᵀ A (AᵀAv/‖AᵀAv‖) = (AᵀAv)ᵀ(AᵀAv)/(‖Av‖⋅‖AᵀAv‖)
 *            = ‖AᵀAv‖²/(‖Av‖⋅‖AᵀAv‖) = ‖AᵀAv‖/‖Av‖ ≥ 0
 * likewise, if we start the iteration with v = Aᵀu/‖Aᵀu‖, then vᵀAᵀu' = ‖AAᵀu‖/‖Aᵀu‖ ≥ 0
 *
 * These actually suggest a different iteration scheme:
 * u <- Av
 * v <- Aᵀu
 * σ ← ‖v‖/‖u‖
 * u <- u/‖u‖
 * v <- v/‖v‖
 * The disadvantage here is that if σ is that ‖v‖ = 𝓞(σ²).
 *
 **/
// The spectral norm is the σ of the dominant singular triplet. If only σ is used,
// the VJP of singular_triplet reduces to ξ ↦ ξ⋅uvᵀ and skips the least-squares solve.
// NOTE: singular_triplet saves A, so A must not be modified in-place before backward.
auto spectral_norm(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    const int64_t maxiter,
    const double atol,
    const double rtol
) -> Tensor {
    static const auto op = c10::Dispatcher::singleton()
        .findSchemaOrThrow("imtskit_special::singular_triplet", "")
        .typed<decltype(singular_triplet)>();
    return std::get<0>(op.call(A, u0, v0, maxiter, atol, rtol));
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def(
        "spectral_norm("
        "Tensor A,"
        "Tensor? u0=None,"
        "Tensor? v0=None,"
        "int maxiter=2048,"
        "float atol=1e-6,"
        "float rtol=1e-6"
        ") -> Tensor"
    );
}

// Autograd, inference and Meta behavior all follow from singular_triplet.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("spectral_norm", &spectral_norm);
}
} // namespace imtskit_special
