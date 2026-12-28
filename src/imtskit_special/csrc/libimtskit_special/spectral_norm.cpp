#include "spectral_norm.h"

#include <ATen/ATen.h>
#include <algorithm> // std::max
#include <cstdint>   // int64_t
#include <tuple>     // std::tuple

// import someLib as sl      ⟶  namespace sl = someLib;
// from someLib import func  ⟶  using someLib::func;
// from someLib import *     ⟶  using namespace someLib;
using torch::Tensor;
using torch::outer;
using torch::autograd::variable_list;
using torch::autograd::AutogradContext;
using torch::autograd::Function;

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
namespace {
    using Triplet = std::tuple<Tensor, Tensor, Tensor>;

    // Number of power iterations between two convergence checks.
    constexpr int64_t INLINE_LOOP_COUNT = 8;

    // Power iteration has data-dependent stopping conditions. Keep it opaque to tracing.
    // NOTE: `budget` is the number of convergence checks, each preceded by INLINE_LOOP_COUNT iterations.
    auto spectral_norm_forward(
        const Tensor &A_in,
        const Tensor &u0,
        const Tensor &v0,
        const int64_t budget,
        const double atol,
        const double rtol
    ) -> Triplet {
        const auto OPTIONS = A_in.options();
        bool converged = false;
        const Tensor ATOL = torch::scalar_tensor(atol, OPTIONS);
        const Tensor RTOL = torch::scalar_tensor(rtol, OPTIONS);

        // Preconditioning: normalize A by its infinity norm
        const Tensor SCALE = A_in.abs().max();
        const Tensor A = A_in / SCALE;
        const Tensor A_t = A.mH();

        Tensor sigma = torch::zeros({}, OPTIONS);
        Tensor u = u0 / linalg_vector_norm(u0);
        Tensor v = v0 / linalg_vector_norm(v0);
        Tensor grad_u = torch::empty_like(u);
        Tensor grad_v = torch::empty_like(v);
        Tensor sigma_u = torch::empty({}, OPTIONS);
        Tensor sigma_v = torch::empty({}, OPTIONS);

        // special case: if SCALE == 0, then A is the zero matrix,
        // and the spectral norm is 0. We can return early to avoid NaNs in the iteration.
        if (SCALE.item<double>() == 0) {
            return {sigma, u, v};
        }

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

        // compute pre-conditioned sigma
        sigma = SCALE * A.mv(v).dot(u);

        // check for NaNs, infinities and non-positive values
        TORCH_CHECK(
            (sigma.isfinite() & (sigma > 0)).all().item<bool>(),
            "Computation resulted in invalid singular value σ=", sigma,
            " for input of shape ", A.sizes(), ". ",
            "Try increasing the number of iterations or the tolerance. ",
            "Currently maxiter=", budget * INLINE_LOOP_COUNT, ", atol=", atol, ", rtol=", rtol, "."
        );
        return {sigma, u, v};
    }

    auto spectral_norm_forward_meta(
        const Tensor &A, const Tensor &u, const Tensor &v,
        int64_t, double, double
    ) -> Triplet {
        return {
            A.new_empty({}),
            u.new_empty_symint(u.sym_sizes()),
            v.new_empty_symint(v.sym_sizes())
        };
    }

    auto spectral_norm_backward(const Tensor &grad, const Tensor &u, const Tensor &v) -> Tensor {
        return grad * outer(u, v);
    }

    struct SpectralNorm : Function<SpectralNorm> {
        static constexpr bool is_traceable = true;

        static auto forward(
            AutogradContext *ctx,
            const Tensor &A,
            const Tensor &u,
            const Tensor &v,
            int64_t budget,
            double atol,
            double rtol
        ) -> Tensor {
            static const auto op = c10::Dispatcher::singleton()
                .findSchemaOrThrow("imtskit_special::_spectral_norm_forward", "")
                .typed<decltype(spectral_norm_forward)>();
            auto [sigma, left, right] = op.call(A, u, v, budget, atol, rtol);
            ctx->save_for_backward({left, right});
            return sigma;
        }

        /** @brief Backward Pass.
         *
         * Analytically, the VJP is ξ ↦ ξ⋅uvᵀ
         *
         * @param ctx: context object
         * @param grad_output: outer gradients
         * @returns g: gradient with respect to inputs
         */
        static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output
        ) -> variable_list {
            static const auto op = c10::Dispatcher::singleton()
                .findSchemaOrThrow("imtskit_special::_spectral_norm_backward", "")
                .typed<decltype(spectral_norm_backward)>();
            const auto saved = ctx->get_saved_variables();
            const Tensor &u = saved[0];
            const Tensor &v = saved[1];
            return {
                op.call(grad_output[0], u, v),
                torch::zeros_like(u),
                torch::zeros_like(v),
                Tensor(),
                Tensor(),
                Tensor()
            };
        }
    };
} // namespace

auto spectral_norm_meta(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    const int64_t maxiter,
    const double atol,
    const double rtol
) -> Tensor {
    TORCH_CHECK_TYPE(A.dim() == 2, "Input must be a 2D matrix.");
    TORCH_CHECK_TYPE(A.is_floating_point(), "Input must be a floating point tensor.");
    const auto M = A.size(0);
    const auto N = A.size(1);
    if (u0.has_value()) {
        TORCH_CHECK_TYPE(u0.value().sizes() == torch::IntArrayRef({M}), "u0 must have shape (M,).");
        TORCH_CHECK_TYPE(u0.value().dtype() == A.dtype(), "u0 must have the same dtype as A.");
    }
    if (v0.has_value()) {
        TORCH_CHECK_TYPE(v0.value().sizes() == torch::IntArrayRef({N}), "v0 must have shape (N,).");
        TORCH_CHECK_TYPE(v0.value().dtype() == A.dtype(), "v0 must have the same dtype as A.");
    }
    TORCH_CHECK_VALUE(maxiter > 0, "maxiter must be a positive integer.");
    TORCH_CHECK_VALUE(atol > 0.0, "atol must be a positive number.");
    TORCH_CHECK_VALUE(rtol > 0.0, "rtol must be a positive number.");
    return A.new_empty({});
}


auto spectral_norm(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    const int64_t maxiter,
    const double atol,
    const double rtol
) -> Tensor {
    TORCH_CHECK_VALUE(maxiter > 0, "maxiter must be a positive integer.");
    const Tensor u = u0.has_value() ? u0.value().detach() : torch::randn({A.size(0)}, A.options());
    const Tensor v = v0.has_value() ? v0.value().detach() : torch::randn({A.size(1)}, A.options());
    // Round down, but always perform at least one block of iterations.
    const int64_t budget = std::max<int64_t>(1, maxiter / INLINE_LOOP_COUNT);
    return SpectralNorm::apply(A, u, v, budget, atol, rtol);
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def("_spectral_norm_forward(Tensor A, Tensor u, Tensor v, int budget, float atol, float rtol)"
          " -> (Tensor, Tensor, Tensor)");
    m.def("_spectral_norm_backward(Tensor grad, Tensor u, Tensor v) -> Tensor");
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
    m.impl("_spectral_norm_forward", &spectral_norm_forward);
    m.impl("spectral_norm", &spectral_norm);
}

// The VJP consists entirely of traceable ATen operations.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("_spectral_norm_backward", &spectral_norm_backward);
}

TORCH_LIBRARY_IMPL(imtskit_special, Autograd, m) {
    m.impl("spectral_norm", &spectral_norm);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("_spectral_norm_forward", &spectral_norm_forward_meta);
    m.impl("spectral_norm", &spectral_norm_meta);
}
} // namespace imtskit_special
