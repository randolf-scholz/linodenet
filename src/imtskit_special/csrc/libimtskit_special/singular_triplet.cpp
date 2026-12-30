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

using torch::optional;
using torch::Tensor;
using torch::outer;
using torch::autograd::variable_list;
using torch::autograd::AutogradContext;
using torch::autograd::Function;

// The math behind this file is explained in `singular_triplet.md`, in the root of the package.
namespace imtskit_special {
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

        // If A is a single row or column, a single step is exact.
        if (A.size(0) == 1) { // u = ±1 and v = Aᵀu/‖A‖
            u = at::copysign(torch::ones_like(u), A.mv(v));
            v = A_t.mv(u);
            v = v / linalg_vector_norm(v);
            converged = true;
        } else if (A.size(1) == 1) { // v = ±1 and u = Av/‖A‖
            u = A.mv(v);
            u = u / linalg_vector_norm(u);
            converged = true;
        }

        // Perform power-iteration until convergence or until the budget is exhausted.
        // NOTE: At least one iteration must precede the convergence check. Only then is
        //   σ = ⟨u∣Av⟩ = ‖Aᵀu‖ ≥ 0, which the check relies on.
        for (int64_t i = 0; i < budget && !converged; i++) {
            // Perform multiple iterations per convergence check, since `.item<bool>()` is
            //   expensive: it has to wait for the GPU.
            #pragma unroll
            for (int64_t j = 0; j < INLINE_LOOP_COUNT; j++) {
                // update u
                at::mv_out(grad_u, A, v);                           // gᵤ ← Av
                at::div_out(u, grad_u, linalg_vector_norm(grad_u)); // u ← gᵤ/‖gᵤ‖
                // update v
                at::mv_out(grad_v, A_t, u);                         // gᵥ ← Aᵀu
                at::div_out(v, grad_v, linalg_vector_norm(grad_v)); // v ← gᵥ/‖gᵥ‖
            }
            // convergence check: ‖Av - σu‖ < α + βσ and ‖Aᵀu - σv‖ < α + βσ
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
        }

        // Emit warning if no convergence within the budget.
        if (!converged) {
            TORCH_WARN(
                "No convergence in ", budget * INLINE_LOOP_COUNT,
                " iterations for input of shape ", A.sizes()
            );
        }

        // compute sigma, undo the normalization of A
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
     * The result is pvᵀ + uqᵀ, where p ⟂ u and q ⟂ v solve the linear system
     *
     *     σp - Aq  = (𝕀ₘ - uuᵀ)g_u
     *     σq - Aᵀp = (𝕀ₙ - vvᵀ)g_v
     *
     * Eliminating one of the unknowns leaves a single system of size min(M, N).
     *
     * @note For repeated largest singular values the derivative does not exist, and the
     *     result may be non-finite. At A = 0 the derivative is defined as zero.
     * @note Uses symbolic sizes and no host sync, so that it can be traced.
     */
    auto singular_vectors_vjp(
        const Tensor &A, const Tensor &sigma_in, const Tensor &u,
        const Tensor &v, const Tensor &g_u, const Tensor &g_v
    ) -> Tensor {
        const auto M = A.sym_size(0);
        const auto N = A.sym_size(1);
        const Tensor is_zero = sigma_in == 0;
        const Tensor sigma = torch::where(is_zero, 1.0, sigma_in);
        // Divide the system by σ. With B = A/σ, ϕ = (𝕀ₘ-uuᵀ)g_u/σ and ψ = (𝕀ₙ-vvᵀ)g_v/σ, it becomes
        //   p - Bq = ϕ  and  q - Bᵀp = ψ
        // This avoids σ², which can overflow or underflow.
        const Tensor B = A / sigma;
        const Tensor B_t = B.mT();
        const Tensor phi = torch::where(is_zero, 0.0, (g_u - at::linalg_vecdot(u, g_u) * u) / sigma);
        const Tensor psi = torch::where(is_zero, 0.0, (g_v - at::linalg_vecdot(v, g_v) * v) / sigma);

        // Eliminate the larger unknown. The remaining matrix is singular, since BBᵀu = u and
        //   BᵀBv = v. Adding uuᵀ or vvᵀ makes it regular if σ is a simple singular value, and
        //   does not change the solution, since p ⟂ u and q ⟂ v.
        Tensor p;
        Tensor q;
        if (M < N) {
            // Insert q = Bᵀp + ψ into the first equation: (𝕀ₘ - BBᵀ)p = ϕ + Bψ
            const Tensor K = at::eye_symint(M, A.options()) + outer(u, u) - B.mm(B_t);
            p = std::get<0>(at::linalg_solve_ex(K, phi + B.mv(psi)));
            q = B_t.mv(p) + psi;
        } else {
            // Insert p = Bq + ϕ into the second equation: (𝕀ₙ - BᵀB)q = ψ + Bᵀϕ
            const Tensor K = at::eye_symint(N, A.options()) + outer(v, v) - B_t.mm(B);
            q = std::get<0>(at::linalg_solve_ex(K, psi + B_t.mv(phi)));
            p = B.mv(q) + phi;
        }

        // Project again, since u and v are only accurate up to the tolerance.
        return outer(p - at::linalg_vecdot(u, p) * u, v)
            + outer(u, q - at::linalg_vecdot(v, q) * v);
    }

    // Call the numerical kernel through the dispatcher, which keeps its data-dependent
    // stopping criterion opaque to tracing. The guard skips the Autograd kernel, which is
    // the caller of this function and would otherwise recurse infinitely.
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

        /** @brief Compute the VJP for the outer gradients ξ, ϕ and ψ of σ, u and v.
         *
         *     ξᵀ(∂σ/∂A)             = ξ⋅uvᵀ
         *     ϕᵀ(∂u/∂A) + ψᵀ(∂v/∂A) = pvᵀ + uqᵀ
         *
         * where p and q are the solutions of the linear system in singular_vectors_vjp.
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

/** @brief Compute the dominant singular triplet (σ, u, v) of a matrix by power iteration.
 *
 * Alternates u ← Av/‖Av‖ and v ← Aᵀu/‖Aᵀu‖ until ‖Av - σu‖ and ‖Aᵀu - σv‖ are both
 * smaller than atol + rtol⋅σ. A is divided by its largest absolute entry beforehand.
 *
 * @param A The input matrix of shape (M, N).
 * @param u0 The initial left vector of shape (M,). Only used if A = 0, since the first
 *     step overwrites it. Sampled randomly by default.
 * @param v0 The initial right vector of shape (N,). Must not be orthogonal to the dominant
 *     right singular vector, otherwise the iteration may silently converge to another
 *     singular triplet. Sampled randomly by default.
 * @param maxiter The maximum number of iterations. Rounded down to a multiple of 8, but at
 *     least 8, since convergence is only checked every 8 iterations.
 * @param atol The absolute tolerance, relative to the largest absolute entry of A.
 * @param rtol The relative tolerance.
 * @return The singular value σ and the unit vectors u and v. The vectors are only unique up
 *     to a common sign. If A = 0, these are zero and the normalized initial vectors.
 *
 * @note Warns if the iteration does not converge, and throws if σ is not finite and positive.
 * @note The iteration converges slowly if the two largest singular values are close. If they
 *     are equal, then u and v are neither unique nor differentiable.
 *
 * This function is the Autograd kernel. The iteration happens in singular_triplet_impl.
 */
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
// the VJP of singular_triplet reduces to ξ ↦ ξ⋅uvᵀ and skips the linear solve.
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

// Called by the Autograd kernel. Inference mode skips Autograd and calls this directly,
// so singular_triplet_impl must itself check the arguments and sample missing vectors.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeExplicitAutograd, m) {
    m.impl("singular_triplet", &singular_triplet_impl);
}

// The entry point outside of inference mode, even if no gradients are required.
TORCH_LIBRARY_IMPL(imtskit_special, Autograd, m) {
    m.impl("singular_triplet", &singular_triplet);
}

// Computes only shapes and dtypes, used by torch.compile and torch.export for tracing.
TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("singular_triplet", &singular_triplet_meta);
}

// Autograd, inference and Meta behavior all follow from singular_triplet.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeImplicitAutograd, m) {
    m.impl("spectral_norm", &spectral_norm);
}
} // namespace imtskit_special
