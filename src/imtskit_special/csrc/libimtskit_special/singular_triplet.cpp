#include "singular_triplet.h"

#include <cmath> // std::isfinite, std::isnan
// ReSharper disable once CppUnusedIncludeDirective
#include <cstdint>
#include <format>
#include <limits> // std::numeric_limits
#include <optional>
#include <string_view>
#include <tuple>
#include <vector>
#include <ATen/ATen.h>
#include <ATen/core/LegacyTypeDispatch.h>  // at::AutoDispatchBelowAutograd
#include <ATen/core/dispatch/Dispatcher.h> // c10::Dispatcher

// The math behind this file is explained in `singular_triplet.md`,
// in the root of the package.
namespace imtskit_special {
using torch::optional, torch::outer, torch::where, torch::randn;
using torch::autograd::variable_list;
using torch::autograd::AutogradContext;
using torch::autograd::Function;

namespace {
    using Triplet = std::tuple<Tensor, Tensor, Tensor>;

    // Keep these checks and messages in sync with the Python fallback.
    void check_singular_triplet_args(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol,
        const std::string_view algorithm // trailing comma
    ) {
        TORCH_CHECK_TYPE(A.dim() == 2, "Input must be a 2D matrix.");
        TORCH_CHECK_TYPE(A.is_floating_point(), "Input must be a floating point tensor.");
        const auto M = A.sym_size(0);
        const auto N = A.sym_size(1);
        if (u0.has_value()) {
            TORCH_CHECK_TYPE(
                u0->dim() == 1 && u0->sym_size(0) == M,
                "u0 must have shape (M,).");
            TORCH_CHECK_TYPE(
                u0.value().dtype() == A.dtype(),
                "u0 must have the same dtype as A.");
        }
        if (v0.has_value()) {
            TORCH_CHECK_TYPE(
                v0->dim() == 1 && v0->sym_size(0) == N,
                "v0 must have shape (N,).");
            TORCH_CHECK_TYPE(
                v0.value().dtype() == A.dtype(),
                "v0 must have the same dtype as A.");
        }
        TORCH_CHECK_VALUE(
            maxiter > 0,
            std::format(
                "maxiter must be a positive integer, got maxiter={}",
                maxiter
            ) // trailing comma
        );
        TORCH_CHECK_VALUE(atol > 0.0, "atol must be a positive number.");
        TORCH_CHECK_VALUE(rtol > 0.0, "rtol must be a positive number.");
        TORCH_CHECK_VALUE(
            algorithm == "power" || algorithm == "one_sided",
            std::format(
                "algorithm must be 'power' or 'one_sided', got algorithm='{}'",
                algorithm
            ) // trailing comma
        );
    }

    // Number of iterations between two convergence checks.
    // TODO: fine tune this parameter.
    constexpr int64_t INLINE_LOOP_COUNT = 8;

    // Dominant singular triplet with diagnostic information.
    struct SingularTripletSolution {
        Tensor sigma;
        Tensor u;
        Tensor v;
        bool converged;
        int64_t steps; // number of iterations
        int64_t maxiter;
        double atol;
        double rtol;

        // Warn if the iteration did not converge, and raise an error if σ is invalid.
        void diagnose() const {
            const auto shape =
                std::format("[{}, {}]", u.size(0), v.size(0)); // shape of A
            if (!converged) {
                TORCH_WARN(
                    std::format(
                        "No convergence in {} iterations for input of shape {}",
                        steps, shape // trailing comma
                    )
                );
            }
            const auto value = sigma.item<double>();
            TORCH_CHECK(
                std::isfinite(value) && value >= 0,
                std::format(
                    "Computation resulted in invalid singular value σ={:g} for input of shape {}."
                    " Try increasing the number of iterations or the tolerance."
                    " Currently maxiter={}, atol={:g}, rtol={:g}.",
                    std::isnan(value) ? std::abs(value) : value, // the sign of NaN is arbitrary
                    shape, maxiter, atol, rtol // trailing comma
                )
            );
        }
    };

    // The counterpart of `_power_iter` in the Python fallback. u0 and v0 need not be
    // normalized and are not modified.
    auto power_iter(
        const Tensor &A_in,
        const Tensor &u0,
        const Tensor &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol // trailing comma
    ) -> SingularTripletSolution {
        // NOTE: These are new tensors, so that the loop can update them in-place.
        Tensor u = u0 / linalg_vector_norm(u0);
        Tensor v = v0 / linalg_vector_norm(v0);

        // Normalize A, so that the tolerances do not depend on its magnitude.
        const Tensor scale = A_in.abs().max();
        if (scale.item<double>() == 0) {
            return {
                .sigma = scale,
                .u = u,
                .v = v,
                .converged = true,
                .steps = 0,
                .maxiter = maxiter,
                .atol = atol,
                .rtol = rtol
            };
        }
        const Tensor A = A_in / scale;
        const Tensor A_t = A.mT();

        // If A is a single row or column, a single step is exact.
        if (A.size(0) == 1) {
            // u = ±1 and v = Aᵀu/‖A‖
            u = at::copysign(torch::ones_like(u), A.mv(v));
            v = A_t.mv(u);
            v = v / linalg_vector_norm(v);
            return {
                .sigma = scale * A.mv(v).dot(u),
                .u = u,
                .v = v,
                .converged = true,
                .steps = 0,
                .maxiter = maxiter,
                .atol = atol,
                .rtol = rtol
            };
        }
        if (A.size(1) == 1) {
            // v = ±1 and u = Av/‖A‖
            u = A.mv(v);
            u = u / linalg_vector_norm(u);
            return {
                .sigma = scale * A.mv(v).dot(u),
                .u = u,
                .v = v,
                .converged = true,
                .steps = 0,
                .maxiter = maxiter,
                .atol = atol,
                .rtol = rtol
            };
        }

        const auto OPTIONS = A.options();
        const Tensor ATOL = torch::scalar_tensor(atol, OPTIONS);
        const Tensor RTOL = torch::scalar_tensor(rtol, OPTIONS);
        Tensor grad_u = torch::empty_like(u);
        Tensor grad_v = torch::empty_like(v);
        Tensor sigma_u = torch::empty({}, OPTIONS);
        Tensor sigma_v = torch::empty({}, OPTIONS);
        // ReSharper disable once CppInitializedValueIsAlwaysRewritten
        bool converged = false;
        int64_t steps = 0;

        // Perform power-iteration until convergence or until the budget is exhausted.
        // NOTE: At least one iteration must precede the convergence check. Only then is
        //   σ = ⟨u∣Av⟩ = ‖Aᵀu‖ ≥ 0, which the check relies on.
        // NOLINTNEXTLINE(cppcoreguidelines-avoid-do-while)
        do {
            // Perform multiple iterations per convergence check,
            // since `.item<bool>()` is expensive: it has to wait for the GPU.
            for (int64_t j = 0; j < INLINE_LOOP_COUNT; j++) {
                // update u
                at::mv_out(grad_u, A, v);                           // gᵤ ← Av
                at::div_out(u, grad_u, linalg_vector_norm(grad_u)); // u ← gᵤ/‖gᵤ‖
                // update v
                at::mv_out(grad_v, A_t, u);                         // gᵥ ← Aᵀu
                at::div_out(v, grad_v, linalg_vector_norm(grad_v)); // v ← gᵥ/‖gᵥ‖
            }
            steps += INLINE_LOOP_COUNT;
            // convergence check: ‖Av - σu‖ < α + βσ and ‖Aᵀu - σv‖ < α + βσ
            at::mv_out(grad_u, A, v);          // gᵤ ← Av
            at::mv_out(grad_v, A_t, u);        // gᵥ ← Aᵀu
            at::dot_out(sigma_u, grad_u, u);   // σᵤ ← ⟨u∣gᵤ⟩
            at::dot_out(sigma_v, grad_v, v);   // σᵥ ← ⟨v∣gᵥ⟩
            grad_u.addcmul_(sigma_u, u, -1.0); // gᵤ ← gᵤ - σᵤu
            grad_v.addcmul_(sigma_v, v, -1.0); // gᵥ ← gᵥ - σᵥv
            converged = (
                (linalg_vector_norm(grad_u) < (ATOL + RTOL * sigma_u))
                & (linalg_vector_norm(grad_v) < (ATOL + RTOL * sigma_v)) // trailing comma
            ).item<bool>();
        } while (!converged && steps + INLINE_LOOP_COUNT <= maxiter);

        return {
            .sigma = scale * A.mv(v).dot(u),
            .u = u,
            .v = v,
            .converged = converged,
            .steps = steps,
            .maxiter = maxiter,
            .atol = atol,
            .rtol = rtol
        };
    }

    // Orthonormalize x in-place against the rows of Q.
    // ReSharper disable once CppParameterMayBeConstPtrOrRef
    void orthonormalize_(Tensor &x, const Tensor &Q) {
        const Tensor Q_t = Q.mT();
        x.addmv_(Q_t, Q.mv(x), 1.0, -1.0); // x ← x - QᵀQx
        const Tensor norm = linalg_vector_norm(x);
        x.addmv_(Q_t, Q.mv(x), 1.0, -1.0);
        const Tensor new_norm = linalg_vector_norm(x);
        // If the second pass still removes a lot, then x only consists of rounding
        // errors. Normalizing it would yield a vector that is not orthogonal to Q.
        const Tensor keep = (new_norm > 0.5 * norm) & (new_norm > 0);
        x.div_(where(keep, new_norm, std::numeric_limits<double>::infinity()));
    }

    // Maximize ‖Ax‖ over all unit vectors x in the span of the rows of V.
    // Afterwards, the rows of V are x, the previous first row.
    // Orthonormalized against x and 0.
    // The rows of AV are updated accordingly.
    // ReSharper disable CppParameterMayBeConstPtrOrRef
    void rayleigh_ritz_(Tensor &V, Tensor &AV, Tensor &V_buf, Tensor &AV_buf) {
        // ReSharper restore CppParameterMayBeConstPtrOrRef
        // Normalize AV first, since its squared entries can overflow in half precision.
        at::div_out(AV_buf, AV, linalg_vector_norm(AV));
        // NOTE: eigh does not support half precision and raises its own error for NaNs.
        // They are still in AV, so they are detected at the end.
        const Tensor gram = AV_buf.mm(AV_buf.mT()).to(at::kDouble).nan_to_num(0.0);
        const Tensor eigvecs = std::get<1>(at::linalg_eigh(gram));
        Tensor a = eigvecs.select(1, -1); // the eigenvalues are in ascending order.
        // The sign of an eigenvector is arbitrary. Pick a₁ ≥ 0, so that v never flips.
        a = a * at::copysign(torch::ones_like(a[0]), a[0]);
        // With s = √(a₂² + a₃²), orthonormalizing e₁ against a yields
        // (s, -a₁a₂/s, -a₁a₃/s). Computing it like this avoids cancellation if a ≈ e₁.
        const Tensor tail = a.slice(0, 1);
        const Tensor s = linalg_vector_norm(tail);
        const Tensor p = at::cat({s.unsqueeze(0), -a[0] * tail / where(s > 0, s, 1.0)});
        const Tensor coef = at::stack({a, p, torch::zeros_like(a)}).to(V.scalar_type());
        at::mm_out(V_buf, coef, V);
        at::mm_out(AV_buf, coef, AV);
        V.copy_(V_buf);
        AV.copy_(AV_buf);
    }

    // The counterpart of `_one_sided_iter` in the Python fallback, with the same
    // contract as power_iter. Always uses the best u = Av/‖Av‖ for the current v,
    // and maximizes ‖Av‖ over span{v, Aᵀu, v⁻}, where v⁻ is the previous iterate.
    // Needs two matrix-vector products per iteration, like the power iteration.
    auto one_sided_iter(
        const Tensor &A_in,
        const Tensor &u0,
        const Tensor &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol // trailing comma
    ) -> SingularTripletSolution {
        // NOTE: These are new tensors, so that the loop can update them in-place.
        Tensor u = u0 / linalg_vector_norm(u0);
        Tensor v = v0 / linalg_vector_norm(v0);

        // Normalize A, so that the tolerances do not depend on its magnitude.
        const Tensor scale = A_in.abs().max();
        if (scale.item<double>() == 0) {
            return {
                .sigma = scale,
                .u = u,
                .v = v,
                .converged = true,
                .steps = 0,
                .maxiter = maxiter,
                .atol = atol,
                .rtol = rtol
            };
        }
        const Tensor A = A_in / scale;
        const Tensor A_t = A.mT();

        const auto OPTIONS = A.options();
        const Tensor ATOL = torch::scalar_tensor(atol, OPTIONS);
        const Tensor RTOL = torch::scalar_tensor(rtol, OPTIONS);

        // The rows of V are the current v, and the previous and new search direction.
        Tensor V = torch::zeros({3, A.size(1)}, OPTIONS);
        Tensor AV = torch::zeros({3, A.size(0)}, OPTIONS);
        Tensor V_buf = torch::empty_like(V);
        Tensor AV_buf = torch::empty_like(AV);
        Tensor sigma;
        // These are views, so they always refer to the current content of V and AV.
        Tensor x = V[0], p = V[1], w = V[2];
        Tensor Ax = AV[0], Aw = AV[2];
        const Tensor V_x = V.narrow(0, 0, 1);
        const Tensor V_xp = V.narrow(0, 0, 2);
        Tensor AV_xp = AV.narrow(0, 0, 2);

        // Pick the best start in span{v₀, Aᵀu₀}.
        x.copy_(v);
        at::mv_out(p, A_t, u);
        orthonormalize_(p, V_x);
        at::mm_out(AV_xp, V_xp, A_t);
        rayleigh_ritz_(V, AV, V_buf, AV_buf);

        // If A is a single row or column, the start is already optimal.
        bool converged = A.size(0) == 1 || A.size(1) == 1;
        int64_t steps = 0;
        while (!converged && (steps == 0 || steps + INLINE_LOOP_COUNT <= maxiter)) {
            for (int64_t j = 0; j < INLINE_LOOP_COUNT; j++) {
                sigma = linalg_vector_norm(Ax);
                at::div_out(u, Ax, sigma); // u ← Av/‖Av‖
                at::mv_out(w, A_t, u);     // w ← Aᵀu
                orthonormalize_(w, V_xp);
                // Only the last row is new, the other products are already known.
                at::mv_out(Aw, A, w);
                rayleigh_ritz_(V, AV, V_buf, AV_buf);
            }
            steps += INLINE_LOOP_COUNT;
            // Remove the rounding errors that accumulated in V and AV.
            // Without this, the iteration can stall in single precision.
            x.div_(linalg_vector_norm(x));
            orthonormalize_(p, V_x);
            at::mm_out(AV_xp, V_xp, A_t);
            // convergence check: ‖Aᵀu - σv‖ < α + βσ
            // NOTE: Av=σu holds by construction, so there is only one residual to check.
            sigma = linalg_vector_norm(Ax);
            at::div_out(u, Ax, sigma);
            at::mv_out(w, A_t, u);
            w.addcmul_(w.dot(x), x, -1.0);
            converged = (linalg_vector_norm(w) < (ATOL + RTOL * sigma)).item<bool>();
        }

        at::div_out(u, Ax, linalg_vector_norm(Ax));
        at::div_out(v, x, linalg_vector_norm(x));
        return {
            .sigma = scale * A.mv(v).dot(u),
            .u = u,
            .v = v,
            .converged = converged,
            .steps = steps,
            .maxiter = maxiter,
            .atol = atol,
            .rtol = rtol
        };
    }

    // Numerical kernel. Checks the arguments, samples missing vectors and runs the
    // algorithm. `maxiter` is rounded down to a multiple of INLINE_LOOP_COUNT,
    // but at least one block of iterations is always performed.
    auto singular_triplet_impl(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol,
        const std::string_view algorithm // trailing comma
    ) -> Triplet {
        check_singular_triplet_args(A, u0, v0, maxiter, atol, rtol, algorithm);
        const Tensor u = u0.has_value() ? *u0 : randn({A.size(0)}, A.options());
        const Tensor v = v0.has_value() ? *v0 : randn({A.size(1)}, A.options());
        const auto solution = algorithm == "power"
            ? power_iter(A, u, v, maxiter, atol, rtol)
            : one_sided_iter(A, u, v, maxiter, atol, rtol);
        solution.diagnose();
        return {solution.sigma, solution.u, solution.v};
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
        const Tensor &A,
        const Tensor &sigma_in,
        const Tensor &u,
        const Tensor &v,
        const Tensor &g_u,
        const Tensor &g_v // trailing comma
    ) -> Tensor {
        const auto M = A.sym_size(0);
        const auto N = A.sym_size(1);
        const Tensor is_zero = sigma_in == 0;
        const Tensor sigma = where(is_zero, 1.0, sigma_in);
        // Divide the system by σ.
        // With B = A/σ, ϕ = (𝕀ₘ-uuᵀ)g_u/σ and ψ = (𝕀ₙ-vvᵀ)g_v/σ, it becomes
        //   p - Bq = ϕ  and  q - Bᵀp = ψ
        // This avoids σ², which can overflow or underflow.
        const Tensor B = A / sigma;
        const Tensor B_t = B.mT();
        const Tensor phi = where(
            is_zero,
            0.0,
            (g_u - at::linalg_vecdot(u, g_u) * u) / sigma // trailing comma
        );
        const Tensor psi = where(
            is_zero,
            0.0,
            (g_v - at::linalg_vecdot(v, g_v) * v) / sigma  // trailing comma
        );

        // Eliminate the larger unknown. The remaining matrix is singular,
        // since BBᵀu = u and BᵀBv = v.
        // Adding uuᵀ or vvᵀ makes it regular if σ is a simple singular value,
        // and does not change the solution, since p ⟂ u and q ⟂ v.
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
    // stopping criterion opaque to tracing. The guard skips the Autograd kernel,
    // which is the caller of this function and would otherwise recurse infinitely.
    auto redispatch_singular_triplet(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol,
        const std::string_view algorithm // trailing comma
    ) -> Triplet {
        static const auto op =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow("imtskit_special::singular_triplet", "")
                .typed<decltype(singular_triplet)>();
        const at::AutoDispatchBelowAutograd guard;
        return op.call(A, u0, v0, maxiter, atol, rtol, algorithm);
    }

    struct SingularTriplet : Function<SingularTriplet> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &A,
            const Tensor &u,
            const Tensor &v,
            const int64_t maxiter,
            const double atol,
            const double rtol,
            const std::string_view algorithm // trailing comma
        ) -> variable_list {
            auto [sigma, left, right] =
                redispatch_singular_triplet(A, u, v, maxiter, atol, rtol, algorithm);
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
        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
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
                    saved[3],
                    saved[0],
                    u,
                    v,
                    phi.defined() ? phi : torch::zeros_like(u),
                    psi.defined() ? psi : torch::zeros_like(v) // trailing comma
                );
            }
            if (grad_output[0].defined()) {
                const Tensor g_sigma = grad_output[0] * outer(u, v);
                grad = grad.defined() ? grad + g_sigma : g_sigma;
            }
            return {grad, Tensor(), Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
        }
    };

    auto singular_triplet_meta(
        const Tensor &A,
        const optional<Tensor> &u0,
        const optional<Tensor> &v0,
        const int64_t maxiter,
        const double atol,
        const double rtol,
        const std::string_view algorithm // trailing comma
    ) -> std::tuple<Tensor, Tensor, Tensor> {
        check_singular_triplet_args(A, u0, v0, maxiter, atol, rtol, algorithm);
        return {
            A.new_empty({}),                     // sigma
            A.new_empty_symint({A.sym_size(0)}), // u
            A.new_empty_symint({A.sym_size(1)})  // v
        };
    }
} // namespace

/** @brief Compute the dominant singular triplet (σ, u, v) of a matrix iteratively.
 *
 * Iterates until ‖Av - σu‖ and ‖Aᵀu - σv‖ are both smaller than atol + rtol⋅σ. A is
 * divided by its largest absolute entry beforehand.
 *
 * @param A The input matrix of shape (M, N).
 * @param u0 The initial left vector of shape (M,). The power iteration only uses it
 *     if A = 0, since the first step overwrites it. Sampled randomly by default.
 * @param v0 The initial right vector of shape (N,).
 *      Must not be orthogonal to the dominant right singular vector,
 *      otherwise the iteration may silently converge to another singular triplet.
 *      Sampled randomly by default.
 * @param maxiter The maximum number of iterations.
 *      Rounded down to a multiple of 8, but at least 8,
 *      since convergence is only checked every 8 iterations.
 * @param atol The absolute tolerance, relative to the largest absolute entry of A.
 * @param rtol The relative tolerance.
 * @param algorithm Either "power" for the power iteration,
 *      which alternates u ← Av/‖Av‖ and v ← Aᵀu/‖Aᵀu‖,
 *      or "one_sided" for a locally optimal ascent, which needs far fewer
 *      iterations if the two largest singular values are close.
 * @return The singular value σ and the unit vectors u and v.
 *      The vectors are only unique up to a common sign.
 *      If A = 0, these are zero and the normalized initial vectors.
 *
 * @note Warns if the iteration does not converge,
 *      and throws if σ is not finite and positive.
 * @note The power iteration converges slowly if the two largest singular values are
 *      close. If they are equal, then u and v are neither unique nor differentiable.
 * @note Saves A for the backward pass, so A must not be modified in-place before it.
 *      If only σ is used, the backward reduces to ξ ↦ ξ⋅uvᵀ and skips the linear solve.
 *
 * This function is the Autograd kernel. The iteration happens in singular_triplet_impl.
 */
auto singular_triplet(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    const int64_t maxiter,
    const double atol,
    const double rtol,
    const std::string_view algorithm // trailing comma
) -> std::tuple<Tensor, Tensor, Tensor> {
    check_singular_triplet_args(A, u0, v0, maxiter, atol, rtol, algorithm);
    // Sample outside the opaque kernel, so that tracing records the rng.
    const Tensor u = u0.has_value() ? u0->detach() : randn({A.size(0)}, A.options());
    const Tensor v = v0.has_value() ? v0->detach() : randn({A.size(1)}, A.options());
    auto output = SingularTriplet::apply(A, u, v, maxiter, atol, rtol, algorithm);
    return {output[0], output[1], output[2]};
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def(
        "singular_triplet("
        "Tensor A,"
        "Tensor? u0=None,"
        "Tensor? v0=None,"
        "int maxiter=2048,"
        "float atol=1e-6,"
        "float rtol=1e-6,"
        "str algorithm='power'"
        ") -> (Tensor, Tensor, Tensor)" // trailing comma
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
} // namespace imtskit_special
