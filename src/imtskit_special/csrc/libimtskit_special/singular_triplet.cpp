#include "singular_triplet.h"

#include <ATen/ATen.h>
#include <ATen/core/LegacyTypeDispatch.h>  // at::AutoDispatchBelowAutograd
#include <ATen/core/dispatch/Dispatcher.h> // c10::Dispatcher
#include <algorithm> // std::max
#include <cmath>     // std::isfinite, std::isnan
#include <vector>
#include <tuple>
#include <optional>
#include <cstdint>

// import someLib as sl      ⟶  namespace sl = someLib;
// from someLib import func  ⟶  using someLib::func;
// from someLib import *     ⟶  using namespace someLib;
using torch::optional;
using torch::Tensor;
using torch::cat;
using torch::outer;
using torch::autograd::variable_list;
using torch::autograd::AutogradContext;
using torch::autograd::Function;

/**
 * TODO: consider solving backward with smaller systems
 *
 * We can use the formula for the 2x2 block inverse to see that we can solve 4 smaller systems instead.
 *  [𝕀ₘ - BBᵀ]x = Φ  [𝕀ₙ - BᵀB]y = BΨ
 *  [𝕀ₙ - BᵀB]w = BᵀΦ  [𝕀ₘ - BBᵀ]z = Ψ
 * Solving 2 m×m and 2 n×n systems instead.
 * torch::Scalar sigma2 = (sigma * sigma).item();
 * Tensor P = addmm(eye(m, A.options()), A, A.t(), sigma2, -1.0);  // σ²𝕀ₘ - AAᵀ
 * Tensor Q = addmm(eye(n, A.options()), A.t(), A, sigma2, -1.0);  // σ²𝕀ₙ - AᵀA
 *
 * Tensor x = std::get<0>(linalg_lstsq(P, sigma*phi, nullopt, nullopt));
 * Tensor w = std::get<0>(linalg_lstsq(Q, A.t().mv(phi), nullopt, nullopt));
 * Tensor y = std::get<0>(linalg_lstsq(P, A.mv(psi), nullopt, nullopt));
 * Tensor z = std::get<0>(linalg_lstsq(Q, sigma*psi, nullopt, nullopt));
 * Tensor p = x + y;
 * Tensor q = w + z;

 * Tensor x, y, z, w;
 * if (phi_nonzero) {
 *     x = std::get<0>(linalg_lstsq(P, sigma*phi, nullopt, nullopt));
 *     w = std::get<0>(linalg_lstsq(Q, A.t().mv(phi), nullopt, nullopt));
 * } else {
 *     x = torch::zeros_like(phi);
 *     w = torch::zeros_like(psi);
 * }
 * if (psi_nonzero) {
 *     y = std::get<0>(linalg_lstsq(P, A.mv(psi), nullopt, nullopt));
 *     z = std::get<0>(linalg_lstsq(Q, sigma*psi, nullopt, nullopt));
 * } else {
 *     y = torch::zeros_like(phi);
 *     z = torch::zeros_like(psi);
 * }
 */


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

/** @brief Compute the singular triplet of a matrix.
 *
 * @details Formalizing as an optimization problem:
 * By Eckard-Young Theorem: min_{u,v} ‖A - σuvᵀ‖² s.t. ‖u‖₂ = ‖v‖₂ = 1
 * Equivalently: max_{u,v} ⟨A∣uvᵀ⟩ s.t. ‖u‖₂ = ‖v‖₂ = 1
 *
 * @details This is a non-convex QCQP, in standard form:
 * max_{(u,v)}  ½ [u, v]ᵀ [[0, A], [Aᵀ, 0]] [u, v]
 * s.t. [u, v]ᵀ [[𝕀ₘ, 0], [0, 0]] [u, v] - 1 =0
 * and  [u, v]ᵀ [[0, 0], [0, 𝕀ₙ]] [u, v] - 1 =0
 *
 * @ref https://math.stackexchange.com/questions/4658991
 * @ref https://math.stackexchange.com/questions/4697688
 *
 * Lagrangian: L(u,v,λ,μ) = uᵀAv - λ(uᵀu - 1) - μ(vᵀv - 1)
 *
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
 *     The normalized gradient stopping criterion is ‖∇L‖ ≤ α + β⋅‖L‖,
 *     which takes into account the magnitude of the gradient and the magnitude of the function value.
 *     In our case ‖L‖ = |vᵀAu| is the estimated singular value
 *     and ‖∇L‖² = ‖(Av-2λu, Aᵀu-2μv)‖² = ‖Av-2λu‖² + ‖Aᵀu-2μv‖² = ‖Av-σu‖² + ‖Aᵀu-σv‖²
 *
 *     Specifically, in the first residual σ=‖ũ‖ and in the second residual σ=‖ṽ‖.
 *     When working with IEEE 754 floating point numbers, we generally need to use a relative tolerance,
 *     since the absolute tolerance depends on the magnitude of the function value.
 *
 *     Thus, the condition for convergence is
 *
 *     (I)     ‖Avₖ-σₖuₖ‖ ≤ α + β⋅|σₖ| and ‖Aᵀuₖ-σₖvₖ‖ ≤ α + β⋅|σₖ|
 *
 *     Assuming that σₖ≥0 this simplifies towards
 *
 *     (II)    ‖Avₖ-σₖuₖ‖ ≤ α + β⋅σₖ and ‖Aᵀuₖ-σₖvₖ‖ ≤ α + β⋅σₖ
 *
 *     Moreover, we can substitute ũₖ﹢₁=Avₖ and ṽₖ﹢₁=Aᵀuₖ to get
 *
 *     (III)   ‖ũₖ﹢₁ - σₖuₖ‖ ≤ α + β⋅σₖ and ‖ṽₖ﹢₁ - σₖvₖ‖ ≤ α + β⋅σₖ
 *
 *     secondly, we note that σₖ = ‖ũₖ‖ or σₖ = ‖ṽₖ‖, and uₖ = ũₖ/‖ũₖ‖ and vₖ = ṽₖ/‖ṽₖ‖,
 *     i.e. σₖuₖ = ũₖ and σₖvₖ = ṽₖ. Ergo (III) simplifies to
 *
 *     (IV)   ‖ũₖ﹢₁ - ũₖ‖ ≤ α + β ‖ũₖ‖ and ‖ṽₖ﹢₁ - ṽₖ‖ ≤ α + β ‖ṽₖ‖
 *
 *     The disadvantage of (IV) is the additional memory requirement for storing ũₖ and ṽₖ.
 *     Instead, we could also write:
 *
 *     (V)    ‖σₖ₊₁uₖ₊₁ - σₖuₖ‖ ≤ α + β⋅σₖ and ‖σₖ₊₁vₖ₊₁ - σₖvₖ‖ ≤ α + β⋅σₖ
 *
 *     which raises the question whether normalized or non-normalized vectors should be
 *     memorized between iterations. We allow the user to specify an initial guess,
 *     which begs the question whether the initial guess should be assumed to be normalized or not.
 *     In particular, if no initial guess is given, then the random initialization must be normalized.
 *
 *     This suggests that one should normalize at the start of the for loop, as well as after
 *     the final iteration. In particular, this ensures that the prediction yields normalized
 *     vectors even when MAXITER is set to 0, and the loop is not executed at all.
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
 *     Assuming ‖ũ‖>1, we can drop the first term. Squaring gives the final criterion:
 *
 *     ‖u'-u‖² ≤ β²
 *
 * @note (PL-condition):
 *      The PL-condition is ½‖∇²f(x)‖² ≥ C (f(x) - f⁎),
 *      i.e. the gradient grows as a quadratic function of the distance to the optimum.
 *
 *      Combining with the assumption that ∇f is lipschitz continuous with constant L,
 *      one can prove that the gradient descent method converges with rate 𝓞(1/k),
 *      even when f is non-convex.
 *
 * @note Yet another stopping criterion:
 *      Fundamentally it is about finding uvᵀ, hence we should consider ‖ũṽᵀ - uvᵀ‖ ≤ α + β‖uvᵀ‖
 *      Assuming the vectors are normalized, and noting that ‖uvᵀ‖² = ‖u‖²‖v‖², we get
 *
 *      ‖ũṽᵀ - uvᵀ‖² = ‖ũ‖²‖ṽ‖² -2⟨ũ,u⟩⟨ṽ,v⟩ + ‖u‖²‖v‖² = 2(1-⟨ũ,u⟩⟨ṽ,v⟩)
 *
 *      Which simplifies the stopping criterion towards: ⟨ũ,u⟩⟨ṽ,v⟩ ≥ 2 - (α + β)²
 *      In particular, we could get away with only a single tolerance parameter ξ = α + β.
 *      Note that this has a failure mode: if ũ ≈ -u and ṽ ≈ -v, then the criterion is satisfied.
 *      But this can never happen in practice, since effectively ũ ∝ AAᵀu and ṽ ∝ AᵀAv.
 *      And both AAᵀ and AᵀA are positive semi-definite, hence ũ and ṽ can never be antiparallel.
 *
 *      Adding σ into the equation:
 *
 *      ‖σ̃ũṽᵀ - σuvᵀ‖² = σ̃²‖ũ‖²‖ṽ‖² -2σ̃σ⟨ũ,u⟩⟨ṽ,v⟩ + σ²‖u‖²‖v‖²
 *                     = σ̃² + σ² - 2σ̃σ⟨ũ,u⟩⟨ṽ,v⟩
 *
 *      Our goal is to transform this into c²⋅(1+x), so that we can make use of the upper bound
 *      √(1+x) ≤ 1 + ½x and avoid the expensive square root.
 *
 *                     = (σ̃ - σ)² + 2σ̃σ(1 - ⟨ũ,u⟩⟨ṽ,v⟩)
 *                     = (σ̃ - σ)²(1 + 2⋅(σ̃σ/(σ̃ - σ)²)⋅(1 - ⟨ũ,u⟩⟨ṽ,v⟩))
 *                     = (σ̃ - σ)²(1 + x) where x=2(σ̃σ/(σ̃ - σ)²)(1 - ⟨ũ,u⟩⟨ṽ,v⟩)
 *
 *      Taking the square root and applying the upper bound yields
 *
 *      √(c²(1+x)) = |c|⋅√(1+x)
 *                 ≤ |c|⋅(1+½x) = |σ̃ - σ|⋅(1 + (σ̃σ/(σ̃ - σ)²)(1 - ⟨ũ,u⟩⟨ṽ,v⟩))
 *                              = |σ̃ - σ| + σ̃σ/|σ̃ - σ|(1 - ⟨ũ,u⟩⟨ṽ,v⟩)
 *                              = |σ̃ - σ| + (1 - ⟨ũ,u⟩⟨ṽ,v⟩)/|σ̃⁻¹-σ⁻¹|
 *
 *      In order for this to be small, we need |σ̃ - σ| to be small and ⟨ũ,u⟩⟨ṽ,v⟩ to be close to 1.
 *      Since the second term is scaled by |σ̃⁻¹-σ⁻¹|⁻¹, the residual in the vectors must be small.
 *      To avoid division by zero, we can use the harmonic mean instead of the arithmetic mean:
 *
 * @note: positiveness of the result
 * given u = Av/‖Av‖ and v' = Aᵀu/‖Aᵀu‖ = Aᵀ(Av/‖Av‖)/‖Aᵀ(Av/‖Av‖)‖ = AᵀAv/‖AᵀAv‖
 * then uᵀAv' = (Av/‖Av‖)ᵀ A (AᵀAv/‖AᵀAv‖) = (AᵀAv)ᵀ(AᵀAv)/(‖Av‖⋅‖AᵀAv‖)
 *            = ‖AᵀAv‖²/(‖Av‖⋅‖AᵀAv‖) = ‖AᵀAv‖/‖Av‖ = ‖Aᵀ(Av/‖Av‖)‖ = ‖Aᵀu‖ = ‖ṽ‖
 * likewise, if we start the iteration with v = Aᵀu/‖Aᵀu‖, then vᵀAᵀu' = ‖ũ‖ ≥ 0
 *
 * These actually suggest a different iteration scheme:
 * u <- Av
 * v <- Aᵀu
 * σ ← ‖v‖/‖u‖
 * u <- u/‖u‖
 * v <- v/‖v‖
 * This has the huge advantage that σ is guaranteed to be positive, whereas the other iteration scheme
 * can produce negative values for σ due to numerical errors.
 * The disadvantage here is that if σ is that ‖v‖ = 𝓞(σ²).
 *
 **/

namespace {
    using Triplet = std::tuple<Tensor, Tensor, Tensor>;

    // Keep these checks and messages in sync with the Python fallback.
    void check_singular_triplet_args(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol
    ) {
        TORCH_CHECK_TYPE(A.dim() == 2, "Input must be a 2D matrix.");
        TORCH_CHECK_TYPE(A.is_floating_point(), "Input must be a floating point tensor.");
        const auto M = A.sym_size(0);
        const auto N = A.sym_size(1);
        if (u0.has_value()) {
            TORCH_CHECK_TYPE(u0->dim() == 1 && u0->sym_size(0) == M, "u0 must have shape (M,).");
            TORCH_CHECK_TYPE(u0.value().dtype() == A.dtype(), "u0 must have the same dtype as A.");
        }
        if (v0.has_value()) {
            TORCH_CHECK_TYPE(v0->dim() == 1 && v0->sym_size(0) == N, "v0 must have shape (N,).");
            TORCH_CHECK_TYPE(v0.value().dtype() == A.dtype(), "v0 must have the same dtype as A.");
        }
        TORCH_CHECK_VALUE(maxiter > 0, "maxiter must be a positive integer, got maxiter=", maxiter);
        TORCH_CHECK_VALUE(atol > 0.0, "atol must be a positive number.");
        TORCH_CHECK_VALUE(rtol > 0.0, "rtol must be a positive number.");
    }

    // Numerical kernel, the counterpart of `_power_iter` in the Python fallback.
    // `maxiter` is rounded down to a multiple of INLINE_LOOP_COUNT.
    auto singular_triplet_impl(
        const Tensor &A_in,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol
    ) -> Triplet {
        check_singular_triplet_args(A_in, u0, v0, maxiter, atol, rtol);

        // Number of power iterations between two convergence checks.
        // TODO: fine tune this parameter.
        static constexpr int64_t INLINE_LOOP_COUNT = 8;

        // Number of convergence checks. Always perform at least one block of iterations.
        const int64_t budget = std::max<int64_t>(1, maxiter / INLINE_LOOP_COUNT);
        const auto OPTIONS = A_in.options();
        bool converged = false;
        const Tensor ATOL = torch::scalar_tensor(atol, OPTIONS);
        const Tensor RTOL = torch::scalar_tensor(rtol, OPTIONS);

        Tensor u = u0.has_value() ? *u0 : torch::randn({A_in.size(0)}, OPTIONS);
        Tensor v = v0.has_value() ? *v0 : torch::randn({A_in.size(1)}, OPTIONS);
        u = u / linalg_vector_norm(u);
        v = v / linalg_vector_norm(v);
        const Tensor scale = A_in.abs().max();
        if (scale.item<double>() == 0) {
            return {scale, u, v};
        }

        const Tensor A = A_in / scale;
        const Tensor A_t = A.mH();
        Tensor grad_u = torch::empty_like(u);
        Tensor grad_v = torch::empty_like(v);
        Tensor sigma_u = torch::empty({}, OPTIONS);
        Tensor sigma_v = torch::empty({}, OPTIONS);

        // Perform power-iteration until convergence or until the budget is exhausted.
        // NOTE: performing at least 2 iterations before the first convergence check is crucial,
        //   since only after two iterations one can guarantee that ⟨u∣Av⟩ > 0 and ⟨v∣Aᵀu⟩ > 0
        for (int64_t i = 0; i < budget; i++) {
            // NOTE: Perform multiple iterations per loop to increase performance.
            //  Checking convergence is expensive, since `.item<bool>()` requires sync with CPU.
            //   The compiler cannot do this optimization on its own because it would change behavior.
            #pragma unroll
            for (int64_t j = 0; j < INLINE_LOOP_COUNT; j++) {
                // update u
                at::mv_out(grad_u, A, v);                           // gᵤ ← Av
                at::div_out(u, grad_u, linalg_vector_norm(grad_u)); // u ← gᵤ/‖gᵤ‖
                // update v
                at::mv_out(grad_v, A_t, u);                         // gᵥ ← Aᵀu
                at::div_out(v, grad_v, linalg_vector_norm(grad_v)); // v ← gᵥ/‖gᵥ‖
            }
            // convergence check
            at::mv_out(grad_u, A, v);                   // gᵤ ← Av
            at::mv_out(grad_v, A_t, u);                 // gᵥ ← Aᵀu
            at::dot_out(sigma_u, grad_u, u);            // σᵤ ← ⟨u∣gᵤ⟩
            at::dot_out(sigma_v, grad_v, v);            // σᵥ ← ⟨v∣gᵥ⟩
            grad_u = grad_u.addcmul_(sigma_u, u, -1.0); // gᵤ ← gᵤ - σᵤu
            grad_v = grad_v.addcmul_(sigma_v, v, -1.0); // gᵥ ← gᵥ - σᵥv
            converged = (
                (linalg_vector_norm(grad_u) < (ATOL + RTOL * sigma_u))
                & (linalg_vector_norm(grad_v) < (ATOL + RTOL * sigma_v))
            ).item<bool>();
            if (converged) { break; }
        }

        // Emit warning if no convergence within the budget.
        if (!converged) {
            TORCH_WARN(
                "No convergence in ", budget * INLINE_LOOP_COUNT,
                " iterations for input of shape ", A.sizes()
            );
        }

        // compute sigma, reverse pre-conditioning
        const Tensor sigma = scale * A.mv(v).dot(u);

        // check for NaNs, infinities and non-positive values
        const auto value = sigma.item<double>();
        TORCH_CHECK(
            std::isfinite(value) && value > 0,
            "Computation resulted in invalid singular value σ=",
            std::isnan(value) ? "nan" : c10::str(value), // the sign of NaN is arbitrary
            " for input of shape ", A.sizes(), ". ",
            "Try increasing the number of iterations or the tolerance. ",
            "Currently maxiter=", maxiter, ", atol=", atol, ", rtol=", rtol, "."
        );

        return {sigma, u, v};
    }

    /** @brief Compute the VJP of the singular vectors with respect to A.
     *
     * Solves the linear system
     *
     *     [ σ(𝕀ₘ + uuᵀ) | -A          ] ⋅ [p] = [ϕ]
     *     [ -Aᵀ         | σ(𝕀ₙ + vvᵀ) ]   [q]   [ψ]
     *
     * The rank one terms make it regular if σ is a simple singular value. They only
     * affect the components of p along u and q along v, which are projected out.
     *
     * @note For repeated largest singular values the derivative does not exist, and the
     *     result may be non-finite. At A = 0 the derivative is defined as zero.
     * @note Uses symbolic sizes and no host sync, so that it can be traced.
     */
    auto singular_vectors_vjp(
        const Tensor &A, const Tensor &sigma_in, const Tensor &u,
        const Tensor &v, const Tensor &phi, const Tensor &psi
    ) -> Tensor {
        const auto M = A.sym_size(0);
        const auto N = A.sym_size(1);
        const Tensor is_zero = sigma_in == 0;
        const Tensor sigma = torch::where(is_zero, 1.0, sigma_in);
        const Tensor K_u = sigma * (at::eye_symint(M, A.options()) + outer(u, u));
        const Tensor K_v = sigma * (at::eye_symint(N, A.options()) + outer(v, v));
        const Tensor K = cat({cat({K_u, -A}, 1), cat({-A.mT(), K_v}, 1)}, 0);
        const Tensor c = torch::where(is_zero, 0.0, cat({phi, psi}, 0));

        const Tensor x = std::get<0>(at::linalg_solve_ex(K, c));
        const Tensor p = x.slice_symint(0, 0, M);
        const Tensor q = x.slice_symint(0, M);

        const Tensor g_u = outer(p - at::linalg_vecdot(u, p) * u, v);
        const Tensor g_v = outer(u, q - at::linalg_vecdot(v, q) * v);
        return g_u + g_v;
    }

    // Redispatch below Autograd to keep the data-dependent stopping criteria opaque to tracing.
    auto redispatch_singular_triplet(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol
    ) -> Triplet {
        static const auto op = c10::Dispatcher::singleton()
            .findSchemaOrThrow("imtskit_special::singular_triplet", "")
            .typed<decltype(singular_triplet)>();
        const at::AutoDispatchBelowAutograd guard;
        return op.call(A, u0, v0, maxiter, atol, rtol);
    }

    struct SingularTriplet : Function<SingularTriplet> {
        static constexpr bool is_traceable = true;

        static auto forward(
            AutogradContext *ctx,
            const Tensor &A, const Tensor &u, const Tensor &v,
            int64_t maxiter, double atol, double rtol
        ) -> variable_list {
            auto [sigma, left, right] = redispatch_singular_triplet(A, u, v, maxiter, atol, rtol);
            ctx->set_materialize_grads(false);
            ctx->save_for_backward({sigma, left, right, A});
            return {sigma, left, right};
        }

        /** @brief Backward Pass.
         *
         * @param ctx: context object
         * @param grad_output: outer gradients
         * @returns g: gradient with respect to inputs
         *
         * Analytically, the VJPs are
         * ξᵀ(∂σ/∂A) = ξ⋅uvᵀ
         * Φᵀ(∂u/∂A) = (𝕀ₘ-uuᵀ)Φ'vᵀ
         * Ψᵀ(∂v/∂A) = uΨ'(𝕀ₙ-vvᵀ)
         *
         * Here, Φ' and Ψ' are the solutions p and q of the linear system in singular_vectors_vjp.
         */
        static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const auto &u = saved[1];
            const auto &v = saved[2];
            const auto &phi = grad_output[1];
            const auto &psi = grad_output[2];

            // For a loss depending only on σ, skip the linear solve.
            Tensor grad;
            if (phi.defined() || psi.defined()) {
                grad = singular_vectors_vjp(
                    saved[3], saved[0], u, v,
                    phi.defined() ? phi : torch::zeros_like(u),
                    psi.defined() ? psi : torch::zeros_like(v)
                );
            }
            if (grad_output[0].defined()) {
                const Tensor g_sigma = grad_output[0] * outer(u, v);
                grad = grad.defined() ? grad + g_sigma : g_sigma;
            }
            return {grad, Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
        }
    };

    auto singular_triplet_meta(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol
    ) -> std::tuple<Tensor, Tensor, Tensor> {
        check_singular_triplet_args(A, u0, v0, maxiter, atol, rtol);
        return {
            A.new_empty({}),                     // sigma
            A.new_empty_symint({A.sym_size(0)}), // u
            A.new_empty_symint({A.sym_size(1)})  // v
        };
    }
} // namespace

auto singular_triplet(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    const int64_t maxiter,
    const double atol,
    const double rtol
) -> std::tuple<Tensor, Tensor, Tensor> {
    check_singular_triplet_args(A, u0, v0, maxiter, atol, rtol);
    // Sample outside the opaque kernel, so that tracing records the random number generation.
    const Tensor u = u0.has_value() ? u0->detach() : torch::randn({A.size(0)}, A.options());
    const Tensor v = v0.has_value() ? v0->detach() : torch::randn({A.size(1)}, A.options());
    auto output = SingularTriplet::apply(A, u, v, maxiter, atol, rtol);
    return {output[0], output[1], output[2]};
}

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
        "singular_triplet("
        "Tensor A,"
        "Tensor? u0=None,"
        "Tensor? v0=None,"
        "int maxiter=2048,"
        "float atol=1e-6,"
        "float rtol=1e-6"
        ") -> (Tensor, Tensor, Tensor)"
    );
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

TORCH_LIBRARY_IMPL(imtskit_special, CompositeExplicitAutograd, m) {
    m.impl("singular_triplet", &singular_triplet_impl);
}

TORCH_LIBRARY_IMPL(imtskit_special, Autograd, m) {
    m.impl("singular_triplet", &singular_triplet);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("singular_triplet", &singular_triplet_meta);
}

// Autograd, inference and Meta behavior all follow from singular_triplet.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("spectral_norm", &spectral_norm);
}
} // namespace imtskit_special
