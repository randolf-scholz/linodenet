#include "gaussian_transport.h"

// ReSharper disable once CppUnusedIncludeDirective
#include <cstdint>
#include <numbers>
#include <tuple>
#include <vector>
#include <ATen/ATen.h>
#include <ATen/core/LegacyTypeDispatch.h>

#include "ndtri_exp.h"
#include "special.h"

namespace imtskit_special {
using torch::where, torch::clamp;
using torch::special::log_ndtr;
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using torch::autograd::variable_list;

namespace {
    constexpr double LOG_HALF = -std::numbers::ln2;
    constexpr double LOG_2PI = 1.8378770664093453;

    void check_bimodal_args(const Tensor &x, const Tensor &μ, const Tensor &σ) {
        TORCH_CHECK_TYPE(x.is_floating_point(), "x must be a float tensor.");
        TORCH_CHECK_TYPE(μ.is_floating_point(), "μ must be a float tensor.");
        TORCH_CHECK_TYPE(σ.is_floating_point(), "σ must be a float tensor.");
        TORCH_CHECK_TYPE(x.dtype() == μ.dtype(), "x and μ must have the same dtype.");
        TORCH_CHECK_TYPE(x.dtype() == σ.dtype(), "x and σ must have the same dtype.");
    }

    void check_mixture_args(
        const Tensor &x,
        const Tensor &ω,
        const Tensor &μ,
        const Tensor &σ // trailing comma
    ) {
        TORCH_CHECK_TYPE(x.is_floating_point(), "x must be a float tensor.");
        TORCH_CHECK_TYPE(ω.is_floating_point(), "ω must be a float tensor.");
        TORCH_CHECK_TYPE(μ.is_floating_point(), "μ must be a float tensor.");
        TORCH_CHECK_TYPE(σ.is_floating_point(), "σ must be a float tensor.");
        TORCH_CHECK_TYPE(ω.dtype() == x.dtype(), "ω and x must have the same dtype.");
        TORCH_CHECK_TYPE(μ.dtype() == x.dtype(), "μ and x must have the same dtype.");
        TORCH_CHECK_TYPE(σ.dtype() == x.dtype(), "σ and x must have the same dtype.");
        TORCH_CHECK_TYPE(ω.dim() == 1, "weights must be 1D.");
        TORCH_CHECK_TYPE(μ.dim() == 1, "mus must be 1D.");
        TORCH_CHECK_TYPE(σ.dim() == 1, "sigmas must be 1D.");
        TORCH_CHECK_TYPE(
            ω.size(0) == μ.size(0) && ω.size(0) == σ.size(0),
            "weights, mus, and sigmas must have the same number of components." // trailing comma
        );
    }

    auto bimodal_value_and_stats(
        const Tensor &x,
        const Tensor &μ, // means
        const Tensor &σ  // sigmas
    ) -> std::tuple<Tensor, Tensor, Tensor> {
        const Tensor μ_abs = μ.abs();
        const Tensor z_plus = (x + μ_abs) / σ;
        const Tensor z_minus = (x - μ_abs) / σ;
        const Tensor log_p =
            LOG_HALF + at::logaddexp(log_ndtr(z_plus), log_ndtr(z_minus));
        const Tensor log_q =
            LOG_HALF + at::logaddexp(log_ndtr(-z_plus), log_ndtr(-z_minus));
        // Switch between lower-tail and upper-tail evaluations to avoid cancellation
        // near 0 and 1.
        const Tensor y = where(
            log_p < LOG_HALF,
            ndtri_exp(log_p),
            -ndtri_exp(log_q) // trailing comma
        ).clamp_(z_minus, z_plus);
        return {y, z_plus, z_minus};
    }

    /*
     * \dv{y}{x} &= ½σ⁻¹(ℯ^{½(y²-z₊²)} + ℯ^{½(y²-z₋²)}) \\
     * \dv{y}{μ} &= ½σ⁻¹(ℯ^{½(y²-z₊²)} - ℯ^{½(y²-z₋²)}) \\
     * \dv{y}{σ} &= -½σ⁻¹(z₊ℯ^{½(y²-z₊²)} + z₋ℯ^{½(y²-z₋²)})
     */
    auto bimodal_to_gaussian_derivatives(
        const Tensor &x,
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const Tensor &y   // trailing comma
    ) -> std::tuple<Tensor, Tensor, Tensor> {
        const Tensor μ_abs = μ.abs();
        const Tensor z_plus = (x + μ_abs) / σ;
        const Tensor z_minus = (x - μ_abs) / σ;
        const Tensor log_σ = σ.log();
        const Tensor μ_sign = μ.sign();
        const Tensor y2 = y.square();
        // Evaluate the two mode contributions in log space to avoid tail underflow.
        const Tensor log_ϕ_plus = LOG_HALF + 0.5 * (y2 - z_plus.square()) - log_σ;
        const Tensor log_ϕ_minus = LOG_HALF + 0.5 * (y2 - z_minus.square()) - log_σ;
        const Tensor hi = maximum(log_ϕ_plus, log_ϕ_minus);
        const Tensor lo = minimum(log_ϕ_plus, log_ϕ_minus);

        // The analytic slope is in [exp(-½(m/σ)²)/σ, 1/σ]; clamp only to absorb drift.
        const Tensor lower_bound = exp(-0.5 * (μ_abs / σ).square()) / σ;
        const Tensor upper_bound = σ.reciprocal();

        const Tensor d_x =
            exp(logaddexp(log_ϕ_plus, log_ϕ_minus)).clamp_(lower_bound, upper_bound);
        const Tensor d_μ_abs =
            sign(log_ϕ_plus - log_ϕ_minus) * exp(hi + log1p(-exp(lo - hi)));
        const Tensor d_μ = μ_sign * d_μ_abs.clamp_(-upper_bound, upper_bound);
        const Tensor d_σ = -(x * d_x + μ_abs * d_μ_abs) / σ;

        return {d_x, d_μ, d_σ};
    }

    auto bimodal_to_gaussian_derivatives2(
        const Tensor &x,
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const Tensor &y   // trailing comma
    ) -> std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> {
        const Tensor μ_abs = μ.abs();
        const Tensor z_plus = (x + μ_abs) / σ;
        const Tensor z_minus = (x - μ_abs) / σ;
        const Tensor log_σ = σ.log();
        const Tensor μ_sign = μ.sign();
        const Tensor y2 = y.square();
        const Tensor log_ϕ_plus = 0.5 * (y2 - z_plus.square()) - log_σ + LOG_HALF;
        const Tensor log_ϕ_minus = 0.5 * (y2 - z_minus.square()) - log_σ + LOG_HALF;
        const Tensor log_norm = at::logaddexp(log_ϕ_plus, log_ϕ_minus);

        Tensor d_x = log_norm.exp();
        const Tensor w_plus = (log_ϕ_plus - log_norm).exp();
        const Tensor w_minus = (log_ϕ_minus - log_norm).exp();
        const Tensor d_μ_abs = d_x * (w_plus - w_minus);
        const Tensor d_σ_exact =
            -(0.5 * (z_plus + z_minus) * d_x + (μ_abs / σ) * d_μ_abs);

        const Tensor lower_bound = (-0.5 * (μ_abs / σ).square()).exp() / σ;
        const Tensor upper_bound = σ.reciprocal();
        // TODO: shouldn't this clamp be applied immediately?
        d_x = d_x.clamp_(lower_bound, upper_bound);
        const Tensor d_μ = μ_sign * d_μ_abs.clamp_(-upper_bound, upper_bound);

        // Reuse d_x as the common scale so only the normalized two-mode weights
        // need to be carried into the second-derivative terms.
        const Tensor z_avg = z_plus * w_plus + z_minus * w_minus;
        const Tensor z_diff = z_plus * w_plus - z_minus * w_minus;
        const Tensor z2_avg = z_plus.square() * w_plus + z_minus.square() * w_minus;
        const Tensor z_term_sum = d_x * z_avg / σ;
        const Tensor z_term_diff = d_x * z_diff / σ;
        const Tensor z2_term_sum = d_x * z2_avg / σ;

        const Tensor d2_x = y * d_x.square() - z_term_sum;
        const Tensor d2_μ = μ_sign * (y * d_x * d_μ_abs - z_term_diff);
        const Tensor d2_σ = y * d_x * d_σ_exact - d_x / σ + z2_term_sum;

        return {d_x, d_μ, d_σ_exact, d2_x, d2_μ, d2_σ};
    }

    auto gaussian_to_bimodal_guess(
        const Tensor &x,
        const Tensor &μ,
        const Tensor &σ // trailing comma
    ) -> Tensor {
        // Match the slope at the origin with the hard-bend surrogate to get a cheap
        // initial guess for the safeguarded Newton iteration.
        const Tensor λ = exp(-0.5 * (μ / σ).square()) / σ;
        return hard_bend(x, λ, μ, σ.reciprocal());
    }

    auto mixture_value_and_stats(
        const Tensor &x,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ   // sigmas
    ) -> std::tuple<Tensor, Tensor, Tensor> {
        const Tensor z = (x.unsqueeze(-1) - μ) / σ;
        const Tensor log_w = ω.log();
        const Tensor log_p = logsumexp(log_w + log_ndtr(z), -1);
        const Tensor log_q = logsumexp(log_w + log_ndtr(-z), -1);
        const Tensor lower = std::get<0>(z.min(-1));
        const Tensor upper = std::get<0>(z.max(-1));
        // Switch between lower-tail and upper-tail evaluations to avoid cancellation
        // near 0 and 1.
        const Tensor y = where(
            log_p < LOG_HALF,
            ndtri_exp(log_p),
            -ndtri_exp(log_q) // trailing comma
        ).clamp_(lower, upper);

        return {y, z, log_w};
    }

    /*
     * ∂y/∂x &= ∑ₖ (ωₖ/σₖ) ℯ^{½(y²-zₖ²)}, \\
     * ∂y/∂ωₖ &= \sqrt{2π} ℯ^{½y²}(Φ(zₖ) - (1/n)∑ⱼΦ(zⱼ)), \\
     * ∂y/∂μₖ &= -(ωₖ/σₖ) ℯ^{½(y²-zₖ²)}, \\
     * ∂y/∂σₖ &= -(ωₖ zₖ/σₖ) ℯ^{½(y²-zₖ²)}.
     */
    auto mixture_to_gaussian_derivatives(
        const Tensor &x,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const Tensor &y   // trailing comma
    ) -> std::tuple<Tensor, Tensor, Tensor, Tensor> {
        const Tensor z = (x.unsqueeze(-1) - μ) / σ;
        const Tensor log_ω = ω.log();
        const Tensor log_σ = σ.log();
        const Tensor y2 = y.square();
        // exp(½(y² - zₖ²)) = φ(zₖ) / φ(y)
        const Tensor log_ratio = 0.5 * (y2.unsqueeze(-1) - z.square());
        // (ωₖ / σₖ) exp(½(y² - zₖ²)) appears in ∂y/∂x, ∂y/∂μₖ, and ∂y/∂σₖ.
        const Tensor scaled_ratio = exp(log_ratio + log_ω - log_σ);

        const Tensor d_x = scaled_ratio.sum(-1);
        const Tensor d_μ = -scaled_ratio;
        const Tensor d_σ = z * -scaled_ratio;

        // ∂y/∂ωₖ = √(2π) ℯ^{½y²}⋅(Φ(zₖ) - (1/n)∑ⱼΦ(zⱼ)).
        // Factor max(log Φ(±zₖ)) to keep the centered CDF difference in a stable range.
        const Tensor log_pdf_u = (-0.5 * (LOG_2PI + y2)).unsqueeze(-1);
        // When y≥0, use Φ(z) = 1 - Φ(-z) to avoid cancellation between CDFs close to 1.
        const Tensor sign = where(y < 0, 1.0, -1.0).to(y.dtype()).unsqueeze(-1);
        const Tensor log_ϕ = log_ndtr(sign * z);
        const Tensor log_ϕ_max = std::get<0>(log_ϕ.max(-1, true));
        const Tensor ϕ_scaled = exp(log_ϕ - log_ϕ_max);
        const Tensor ϕ_centered = ϕ_scaled - ϕ_scaled.mean(-1, true);
        const Tensor d_ω = sign * exp(log_ϕ_max - log_pdf_u) * ϕ_centered;

        return {d_x, d_ω, d_μ, d_σ};
    }

    auto mixture_to_gaussian_derivatives2(
        const Tensor &x,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const Tensor &y   // trailing comma
    ) -> std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> {
        const Tensor z = (x.unsqueeze(-1) - μ) / σ;
        const Tensor log_w = ω.log();
        const Tensor log_σ = σ.log();
        const Tensor y2 = y.square();
        const Tensor log_ratio = 0.5 * (y2.unsqueeze(-1) - z.square());
        const Tensor scaled_ratio = (log_ratio + log_w - log_σ).exp();

        const Tensor d_x = scaled_ratio.sum(-1);
        const Tensor d_μ = -scaled_ratio;
        const Tensor d_σ = -z * scaled_ratio;

        const Tensor log_pdf_u = (-0.5 * (LOG_2PI + y2)).unsqueeze(-1);
        // When y≥0, use Φ(z) = 1 - Φ(-z) to avoid cancellation between CDFs close to 1.
        const Tensor sign = where(y < 0, 1.0, -1.0).to(y.dtype()).unsqueeze(-1);
        const Tensor log_ϕ = log_ndtr(sign * z);
        const Tensor log_ϕ_max = std::get<0>(log_ϕ.max(-1, true));
        const Tensor ϕ_scaled = (log_ϕ - log_ϕ_max).exp();
        const Tensor ϕ_centered = ϕ_scaled - ϕ_scaled.mean(-1, true);
        const Tensor d_ω = sign * (log_ϕ_max - log_pdf_u).exp() * ϕ_centered;

        // Eₖ / σₖ reappears in multiple mixed second derivatives, so keep that
        // common factor grouped before forming the final Jacobian entries.
        const Tensor e_over_σ = (log_ratio - log_σ).exp();
        const Tensor d2_x = y * d_x.square() + (d_σ / σ).sum(-1);
        const Tensor d2_ω =                           // <br>
            y.unsqueeze(-1) * d_x.unsqueeze(-1) * d_ω // <br>
            + e_over_σ                                // <br>
            - e_over_σ.mean(-1, true);
        const Tensor d2_μ = y.unsqueeze(-1) * d_x.unsqueeze(-1) * d_μ - d_σ / σ;
        const Tensor d2_σ = y.unsqueeze(-1) * d_x.unsqueeze(-1) * d_σ
            + (z.square() - 1) * scaled_ratio / σ;

        return {d_x, d_ω, d_μ, d_σ, d2_x, d2_ω, d2_μ, d2_σ};
    }

    auto bimodal_to_gaussian_with_grad_impl(
        const Tensor &x,
        const Tensor &μ,
        const Tensor &σ // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const auto [fx, z_plus, z_minus] = bimodal_value_and_stats(x, μ, σ);
        const Tensor log_σ = σ.log();
        const Tensor lower_bound = exp(-0.5 * (μ / σ).square()) / σ;
        const Tensor upper_bound = σ.reciprocal();
        const Tensor y2 = fx.square();
        const Tensor log_ϕ_plus = 0.5 * (y2 - z_plus.square()) - log_σ + LOG_HALF;
        const Tensor log_ϕ_minus = 0.5 * (y2 - z_minus.square()) - log_σ + LOG_HALF;
        const Tensor d_fx =                         // <br>
            exp(logaddexp(log_ϕ_plus, log_ϕ_minus)) // <br>
                .clamp_(lower_bound, upper_bound);

        return {fx, d_fx};
    }

    auto gaussian_to_bimodal_with_grad_impl(
        const Tensor &y,
        const Tensor &μ,
        const Tensor &σ,
        const int64_t maxiter // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const Tensor μ_abs = μ.abs();
        Tensor lower = σ * y - μ_abs;
        Tensor upper = σ * y + μ_abs;
        Tensor x = gaussian_to_bimodal_guess(y, μ, σ);
        x = x.clamp_(lower, upper);
        auto [fx, d_fx] = bimodal_to_gaussian_with_grad_impl(x, μ, σ);
        Tensor residual = fx - y;

        for (int64_t i = 0; i < maxiter; ++i) {
            // Since T is monotone, the sign of the residual tells us which side of the
            // bracket still contains the inverse solution.
            lower = where(residual < 0, x, lower);
            upper = where(residual > 0, x, upper);
            const Tensor x_newton = x - residual / d_fx;
            const Tensor x_bisect = 0.5 * (lower + upper);
            x = where(
                (x_newton >= lower) & (x_newton <= upper),
                x_newton,
                x_bisect // trailing comma
            ).clamp_(lower, upper);
            std::tie(fx, d_fx) = bimodal_to_gaussian_with_grad_impl(x, μ, σ);
            residual = fx - y;
        }

        return {x, d_fx.reciprocal()};
    }

    auto mixture_to_gaussian_with_grad_impl(
        const Tensor &x,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ   // sigmas
    ) -> std::tuple<Tensor, Tensor> {
        const auto [fx, z, log_ω] = mixture_value_and_stats(x, ω, μ, σ);
        const Tensor log_σ = σ.log();
        const Tensor log_ratio = 0.5 * (fx.square().unsqueeze(-1) - z.square());
        const Tensor d_fx = exp(log_ratio + log_ω - log_σ).sum(-1);
        return {fx, d_fx};
    }

    auto gaussian_to_mixture_with_grad_impl(
        const Tensor &y,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const int64_t maxiter // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        // Each component alone would invert y to xₖ = μₖ + σₖy. The mixture inverse
        // must lie between the smallest and largest of these affine tail candidates,
        // so we use their pointwise min/max as a safe bracket and their weighted mean
        // as a cheap initial guess for the safeguarded Newton iteration.
        const Tensor lines = μ + σ * y.unsqueeze(-1);
        Tensor lower = std::get<0>(lines.min(-1));
        Tensor upper = std::get<0>(lines.max(-1));
        Tensor x = at::linalg_vecdot(ω, lines, -1);
        x = x.clamp_(lower, upper);
        auto [fx, d_fx] = mixture_to_gaussian_with_grad_impl(x, ω, μ, σ);
        Tensor residual = fx - y;

        for (int64_t i = 0; i < maxiter; ++i) {
            // Since T is monotone, the sign of the residual tells us which side of the
            // bracket still contains the inverse solution.
            lower = where(residual < 0, x, lower);
            upper = where(residual > 0, x, upper);
            const Tensor x_newton = x - residual / d_fx;
            const Tensor x_bisect = 0.5 * (lower + upper);
            x = where(
                (x_newton >= lower) & (x_newton <= upper),
                x_newton,
                x_bisect // trailing comma
            ).clamp_(lower, upper);
            std::tie(fx, d_fx) = mixture_to_gaussian_with_grad_impl(x, ω, μ, σ);
            residual = fx - y;
        }

        return {x, d_fx.reciprocal()};
    }

    auto bimodal_to_gaussian_impl(
        const Tensor &x,
        const Tensor &μ,
        const Tensor &σ // trailing comma
    ) -> Tensor {
        return std::get<0>(bimodal_value_and_stats(x, μ, σ));
    }

    auto gaussian_to_bimodal_impl(
        const Tensor &y,
        const Tensor &μ,
        const Tensor &σ,
        const int64_t maxiter // trailing comma
    ) -> Tensor {
        return std::get<0>(gaussian_to_bimodal_with_grad_impl(y, μ, σ, maxiter));
    }

    auto mixture_to_gaussian_impl(
        const Tensor &x,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ   // sigmas
    ) -> Tensor {
        return std::get<0>(mixture_value_and_stats(x, ω, μ, σ));
    }

    auto gaussian_to_mixture_impl(
        const Tensor &y,
        const Tensor &ω,  // weights
        const Tensor &μ,  // means
        const Tensor &σ,  // sigmas
        const int64_t maxiter // trailing comma
    ) -> Tensor {
        return std::get<0>(gaussian_to_mixture_with_grad_impl(y, ω, μ, σ, maxiter));
    }

    struct BimodalToGaussian : Function<BimodalToGaussian> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &x,
            const Tensor &μ,
            const Tensor &σ // trailing comma
        ) -> Tensor {
            const Tensor y = bimodal_to_gaussian_impl(x, μ, σ);
            ctx->save_for_backward({x, μ, σ, y});
            return y;
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &μ = saved[1];
            const Tensor &σ = saved[2];
            const Tensor &y = saved[3];

            const Tensor &g = grad_output[0];
            const auto [d_x, d_μ, d_σ] = bimodal_to_gaussian_derivatives(x, μ, σ, y);

            return {g * d_x, g * d_μ, g * d_σ};
        }
    };

    struct BimodalToGaussianValueAndGrad : Function<BimodalToGaussianValueAndGrad> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &x,
            const Tensor &μ,
            const Tensor &σ // trailing comma
        ) -> variable_list {
            const auto [y, d_x] = bimodal_to_gaussian_with_grad_impl(x, μ, σ);
            ctx->save_for_backward({x, μ, σ, y});
            return {y, d_x};
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &μ = saved[1];
            const Tensor &σ = saved[2];
            const Tensor &y = saved[3];

            const Tensor &grad_y = grad_output[0];
            const Tensor &grad_dy = grad_output[1];

            // clang-format off
            const auto [
                d_x, d_μ, d_σ,
                d2_x, d2_μ, d2_σ
            ] = bimodal_to_gaussian_derivatives2(x, μ, σ, y);
            // clang-format on

            return {
                // clang-format off
                grad_y * d_x + grad_dy * d2_x,
                grad_y * d_μ + grad_dy * d2_μ,
                grad_y * d_σ + grad_dy * d2_σ,
                // clang-format on
            };
        }
    };

    struct GaussianToBimodal : Function<GaussianToBimodal> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &y,
            const Tensor &μ,
            const Tensor &σ,
            const int64_t maxiter // trailing comma
        ) -> Tensor {
            const Tensor x = gaussian_to_bimodal_impl(y, μ, σ, maxiter);
            ctx->save_for_backward({x, μ, σ, y});
            return x;
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &μ = saved[1];
            const Tensor &σ = saved[2];
            const Tensor &y = saved[3];
            const Tensor &g = grad_output[0];

            const auto [d_x, d_μ, d_σ] = bimodal_to_gaussian_derivatives(x, μ, σ, y);

            const Tensor upper_bound = σ * exp(0.5 * (μ / σ).square());

            const Tensor grad_y = clamp(d_x.reciprocal(), σ, upper_bound);
            const Tensor grad_μ = clamp(-d_μ * grad_y, -1, +1);
            const Tensor grad_σ = -d_σ * grad_y;

            return {g * grad_y, g * grad_μ, g * grad_σ, Tensor()};
        }
    };

    struct GaussianToBimodalValueAndGrad : Function<GaussianToBimodalValueAndGrad> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &y,
            const Tensor &μ,
            const Tensor &σ,
            const int64_t maxiter // trailing comma
        ) -> variable_list {
            const auto [x, d_fx] = gaussian_to_bimodal_with_grad_impl(y, μ, σ, maxiter);
            ctx->save_for_backward({x, μ, σ, y});
            return {x, d_fx};
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &μ = saved[1];
            const Tensor &σ = saved[2];
            const Tensor &fx = saved[3];

            const Tensor &grad_x = grad_output[0];
            const Tensor &grad_dx = grad_output[1];

            // clang-format off
            const auto [
                d_x, d_μ, d_σ,
                d2_x, d2_μ, d2_σ
            ] = bimodal_to_gaussian_derivatives2(x, μ, σ, fx);
            // clang-format on
            const Tensor dx_inv = d_x.reciprocal();

            const Tensor upper_bound = σ * (0.5 * (μ / σ).square()).exp();
            const Tensor d_y = clamp(dx_inv, σ, upper_bound);
            const Tensor d_μ_inv = clamp(-d_μ * dx_inv, -1, +1);
            const Tensor d_σ_inv = -d_σ * dx_inv;

            // j = ∂x/∂y = (∂T/∂x)⁻¹, so differentiating the inverse map once more
            // introduces the cubic power of dx_inv in these Jacobian-output terms.
            const Tensor dx_inv3 = dx_inv.pow(3);
            const Tensor j_y = -d2_x * dx_inv3;
            const Tensor j_μ = (d2_x * d_μ - d2_μ * d_x) * dx_inv3;
            const Tensor j_σ = (d2_x * d_σ - d2_σ * d_x) * dx_inv3;

            return {
                // clang-format off
                grad_x * d_y     + grad_dx * j_y,
                grad_x * d_μ_inv + grad_dx * j_μ,
                grad_x * d_σ_inv + grad_dx * j_σ,
                Tensor()
                // clang-format on
            };
        }
    };

    struct MixtureToGaussian : Function<MixtureToGaussian> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &x,
            const Tensor &ω,  // weights
            const Tensor &μ,  // means
            const Tensor &σ   // sigmas
        ) -> Tensor {
            const Tensor y = mixture_to_gaussian_impl(x, ω, μ, σ);
            ctx->save_for_backward({x, ω, μ, σ, y});
            return y;
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &ω = saved[1];
            const Tensor &μ = saved[2];
            const Tensor &σ = saved[3];
            const Tensor &y = saved[4];

            const Tensor &g = grad_output[0];

            const auto [d_x, d_ω, d_μ, d_σ] =
                mixture_to_gaussian_derivatives(x, ω, μ, σ, y);
            return {
                // clang-format off
                g               * d_x,
                g.unsqueeze(-1) * d_ω,
                g.unsqueeze(-1) * d_μ,
                g.unsqueeze(-1) * d_σ,
                // clang-format on
            };
        }
    };

    struct MixtureToGaussianValueAndGrad : Function<MixtureToGaussianValueAndGrad> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &x,
            const Tensor &ω,
            const Tensor &μ,
            const Tensor &σ // trailing comma
        ) -> variable_list {
            const auto [y, d_x] = mixture_to_gaussian_with_grad_impl(x, ω, μ, σ);
            ctx->save_for_backward({x, ω, μ, σ, y});
            return {y, d_x};
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &ω = saved[1];
            const Tensor &μ = saved[2];
            const Tensor &σ = saved[3];
            const Tensor &y = saved[4];

            const Tensor &grad_y = grad_output[0];
            const Tensor &grad_dy = grad_output[1];

            // clang-format off
            const auto [
                d_x, d_ω, d_μ, d_σ,
                d2_x, d2_ω, d2_μ, d2_σ
            ] = mixture_to_gaussian_derivatives2(x, ω, μ, σ, y);
            // clang-format on

            return {
                // clang-format off
                grad_y               * d_x + grad_dy               * d2_x,
                grad_y.unsqueeze(-1) * d_ω + grad_dy.unsqueeze(-1) * d2_ω,
                grad_y.unsqueeze(-1) * d_μ + grad_dy.unsqueeze(-1) * d2_μ,
                grad_y.unsqueeze(-1) * d_σ + grad_dy.unsqueeze(-1) * d2_σ,
                // clang-format on
            };
        }
    };

    // Redispatch below Autograd to keep the Newton solve opaque during tracing.
    // Calling the numerical implementation directly would let the compiler
    // decompose the iteration and change the final iterate by a few ulps on CUDA.
    // The inverse map's second derivative, -T″(x) / T′(x)³, can amplify these
    // rounding errors, causing eager and compiled gradients to disagree.
    auto redispatch_gaussian_to_mixture_value_and_grad(
        const Tensor &y,
        const Tensor &ω,
        const Tensor &μ,
        const Tensor &σ,
        const int64_t maxiter // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        static const auto op =
            c10::Dispatcher::singleton()
                .findSchemaOrThrow(
                    "imtskit_special::gaussian_to_mixture_value_and_grad",
                    "")
                .typed<decltype(gaussian_to_mixture_with_grad_impl)>();
        const at::AutoDispatchBelowAutograd guard;
        return op.call(y, ω, μ, σ, maxiter);
    }

    struct GaussianToMixture : Function<GaussianToMixture> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &y,
            const Tensor &ω,
            const Tensor &μ,
            const Tensor &σ,
            const int64_t maxiter // trailing comma
        ) -> Tensor {
            const auto [x, _] =
                redispatch_gaussian_to_mixture_value_and_grad(y, ω, μ, σ, maxiter);
            ctx->save_for_backward({x, ω, μ, σ, y});
            return x;
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &ω = saved[1];
            const Tensor &μ = saved[2];
            const Tensor &σ = saved[3];
            const Tensor &y = saved[4];

            const Tensor &g = grad_output[0];

            const auto [d_x, d_ω, d_μ, d_σ] =
                mixture_to_gaussian_derivatives(x, ω, μ, σ, y);

            const Tensor grad_y = g * d_x.reciprocal();
            const Tensor outer_grad = -grad_y.unsqueeze(-1);

            return {
                // clang-format off
                grad_y,
                outer_grad * d_ω,
                outer_grad * d_μ,
                outer_grad * d_σ,
                Tensor()
                // clang-format on
            };
        }
    };

    struct GaussianToMixtureValueAndGrad : Function<GaussianToMixtureValueAndGrad> {
        [[maybe_unused]] static constexpr bool is_traceable = true;

        [[maybe_unused]] static auto forward(
            AutogradContext *ctx,
            const Tensor &y,
            const Tensor &ω,
            const Tensor &μ,
            const Tensor &σ,
            const int64_t maxiter // trailing comma
        ) -> variable_list {
            const auto [x, d_fx] =
                redispatch_gaussian_to_mixture_value_and_grad(y, ω, μ, σ, maxiter);
            ctx->save_for_backward({x, ω, μ, σ});
            return {x, d_fx};
        }

        [[maybe_unused]] static auto backward(
            const AutogradContext *ctx,
            const variable_list &grad_output // trailing comma
        ) -> variable_list {
            const auto saved = ctx->get_saved_variables();
            const Tensor &x = saved[0];
            const Tensor &ω = saved[1];
            const Tensor &μ = saved[2];
            const Tensor &σ = saved[3];
            // The derivative formulas assume y = T(x). The solver only satisfies this
            // approximately, so differentiate at the y that x maps to exactly.
            const Tensor y = mixture_to_gaussian_impl(x, ω, μ, σ);

            const Tensor &grad_x = grad_output[0];
            const Tensor &grad_dx = grad_output[1];
            // clang-format off
            const auto [
                d_x, d_ω, d_μ, d_σ,
                d2_x, d2_ω, d2_μ, d2_σ
            ] = mixture_to_gaussian_derivatives2(x, ω, μ, σ, y);
            // clang-format on
            const Tensor dx_inv = d_x.reciprocal();
            // Every inverse-map parameter derivative is -(∂T/∂θ)/(∂T/∂x), and the
            // Jacobian-output derivatives reuse the same dx_inv³ factor.
            const Tensor dx_inv3 = dx_inv.pow(3);

            const Tensor &d_y = dx_inv;
            const Tensor d_ω_inv = -d_ω * dx_inv.unsqueeze(-1);
            const Tensor d_μ_inv = -d_μ * dx_inv.unsqueeze(-1);
            const Tensor d_σ_inv = -d_σ * dx_inv.unsqueeze(-1);

            const Tensor j_y = -d2_x * dx_inv3;
            const Tensor j_ω = dx_inv3.unsqueeze(-1)
                * (d2_x.unsqueeze(-1) * d_ω - d2_ω * d_x.unsqueeze(-1));
            const Tensor j_μ = dx_inv3.unsqueeze(-1)
                * (d2_x.unsqueeze(-1) * d_μ - d2_μ * d_x.unsqueeze(-1));
            const Tensor j_σ = dx_inv3.unsqueeze(-1)
                * (d2_x.unsqueeze(-1) * d_σ - d2_σ * d_x.unsqueeze(-1));
            return {
                // clang-format off
                grad_x               * d_y     + grad_dx               * j_y,
                grad_x.unsqueeze(-1) * d_ω_inv + grad_dx.unsqueeze(-1) * j_ω,
                grad_x.unsqueeze(-1) * d_μ_inv + grad_dx.unsqueeze(-1) * j_μ,
                grad_x.unsqueeze(-1) * d_σ_inv + grad_dx.unsqueeze(-1) * j_σ,
                Tensor()
                // clang-format on
            };
        }
    };

    auto bimodal_to_gaussian_meta(
        const Tensor &x,
        const Tensor &mu,
        const Tensor &sigma // trailing comma
    ) -> Tensor {
        check_bimodal_args(x, mu, sigma);
        const auto tensors = at::broadcast_tensors({x, mu, sigma});
        return torch::empty_like(tensors[0]);
    }

    auto bimodal_to_gaussian_with_grad_meta(
        const Tensor &x,
        const Tensor &mu,
        const Tensor &sigma // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const Tensor y = bimodal_to_gaussian_meta(x, mu, sigma);
        return {y, torch::empty_like(y)};
    }

    auto gaussian_to_bimodal_meta(
        const Tensor &y,
        const Tensor &mu,
        const Tensor &sigma,
        const int64_t maxiter // trailing comma
    ) -> Tensor {
        check_bimodal_args(y, mu, sigma);
        TORCH_CHECK_VALUE(maxiter >= 0, "maxiter must be a non-negative integer.");
        const auto tensors = at::broadcast_tensors({y, mu, sigma});
        return torch::empty_like(tensors[0]);
    }

    auto gaussian_to_bimodal_with_grad_meta(
        const Tensor &y,
        const Tensor &mu,
        const Tensor &sigma,
        const int64_t maxiter // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const Tensor x = gaussian_to_bimodal_meta(y, mu, sigma, maxiter);
        return {x, torch::empty_like(x)};
    }

    auto mixture_to_gaussian_meta(
        const Tensor &x,
        const Tensor &weights,
        const Tensor &mus,
        const Tensor &sigmas // trailing comma
    ) -> Tensor {
        check_mixture_args(x, weights, mus, sigmas);
        return torch::empty_like(x);
    }

    auto mixture_to_gaussian_with_grad_meta(
        const Tensor &x,
        const Tensor &weights,
        const Tensor &mus,
        const Tensor &sigmas // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const Tensor y = mixture_to_gaussian_meta(x, weights, mus, sigmas);
        return {y, torch::empty_like(y)};
    }

    auto gaussian_to_mixture_meta(
        const Tensor &y,
        const Tensor &weights,
        const Tensor &mus,
        const Tensor &sigmas,
        const int64_t maxiter // trailing comma
    ) -> Tensor {
        check_mixture_args(y, weights, mus, sigmas);
        TORCH_CHECK_VALUE(maxiter >= 0, "maxiter must be a non-negative integer.");
        return torch::empty_like(y);
    }

    auto gaussian_to_mixture_with_grad_meta(
        const Tensor &y,
        const Tensor &weights,
        const Tensor &mus,
        const Tensor &sigmas,
        const int64_t maxiter // trailing comma
    ) -> std::tuple<Tensor, Tensor> {
        const Tensor x = gaussian_to_mixture_meta(y, weights, mus, sigmas, maxiter);
        return {x, torch::empty_like(x)};
    }
} // namespace

auto bimodal_to_gaussian(
    const Tensor &x,
    const Tensor &mu,
    const Tensor &sigma // trailing comma
) -> Tensor {
    return BimodalToGaussian::apply(x, mu, sigma);
}

auto gaussian_to_bimodal(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    const int64_t maxiter // trailing comma
) -> Tensor {
    return GaussianToBimodal::apply(y, mu, sigma, maxiter);
}

auto mixture_to_gaussian(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // trailing comma
) -> Tensor {
    return MixtureToGaussian::apply(x, weights, mus, sigmas);
}

auto gaussian_to_mixture(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    const int64_t maxiter // trailing comma
) -> Tensor {
    return GaussianToMixture::apply(y, weights, mus, sigmas, maxiter);
}

auto bimodal_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &mu,
    const Tensor &sigma // trailing comma
) -> std::tuple<Tensor, Tensor> {
    auto output = BimodalToGaussianValueAndGrad::apply(x, mu, sigma);
    return {output[0], output[1]};
}

auto gaussian_to_bimodal_value_and_grad(
    const Tensor &y,
    const Tensor &mu,
    const Tensor &sigma,
    const int64_t maxiter // trailing comma
) -> std::tuple<Tensor, Tensor> {
    auto output = GaussianToBimodalValueAndGrad::apply(y, mu, sigma, maxiter);
    return {output[0], output[1]};
}

auto mixture_to_gaussian_value_and_grad(
    const Tensor &x,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas // trailing comma
) -> std::tuple<Tensor, Tensor> {
    auto output = MixtureToGaussianValueAndGrad::apply(x, weights, mus, sigmas);
    return {output[0], output[1]};
}

auto gaussian_to_mixture_value_and_grad(
    const Tensor &y,
    const Tensor &weights,
    const Tensor &mus,
    const Tensor &sigmas,
    const int64_t maxiter // trailing comma
) -> std::tuple<Tensor, Tensor> {
    auto output =
        GaussianToMixtureValueAndGrad::apply(y, weights, mus, sigmas, maxiter);
    return {output[0], output[1]};
}

TORCH_LIBRARY_FRAGMENT(imtskit_special, m) {
    m.def(
        "bimodal_to_gaussian("
        "Tensor _, Tensor mu, Tensor sigma"
        ") -> Tensor");
    m.def(
        "gaussian_to_bimodal("
        "Tensor _, Tensor mu, Tensor sigma, int maxiter"
        ") -> Tensor");
    m.def(
        "mixture_to_gaussian("
        "Tensor _, Tensor weights, Tensor mus, Tensor sigmas"
        ") -> Tensor");
    m.def(
        "gaussian_to_mixture("
        "Tensor _, Tensor weights, Tensor mus, Tensor sigmas, int maxiter"
        ") -> Tensor" // trailing comma
    );
    m.def(
        "bimodal_to_gaussian_value_and_grad("
        "Tensor _, Tensor mu, Tensor sigma"
        ") -> (Tensor, Tensor)" // trailing comma
    );
    m.def(
        "gaussian_to_bimodal_value_and_grad("
        "Tensor _, Tensor mu, Tensor sigma, int maxiter"
        ") -> (Tensor, Tensor)" // trailing comma
    );
    m.def(
        "mixture_to_gaussian_value_and_grad("
        "Tensor _, Tensor weights, Tensor mus, Tensor sigmas"
        ") -> (Tensor, Tensor)" // trailing comma
    );
    m.def(
        "gaussian_to_mixture_value_and_grad("
        "Tensor _, Tensor weights, Tensor mus, Tensor sigmas, int maxiter"
        ") -> (Tensor, Tensor)" // trailing comma
    );
}

// CompositeExplicitAutograd supplies the device-independent forward kernels.
// InferenceMode and AutoDispatchBelowAutograd bypass the Autograd wrappers
// and need these kernels directly. torch.no_grad() only disables recording.
TORCH_LIBRARY_IMPL(imtskit_special, CompositeExplicitAutograd, m) {
    m.impl("bimodal_to_gaussian", &bimodal_to_gaussian_impl);
    m.impl("gaussian_to_bimodal", &gaussian_to_bimodal_impl);
    m.impl("mixture_to_gaussian", &mixture_to_gaussian_impl);
    m.impl("gaussian_to_mixture", &gaussian_to_mixture_impl);
    m.impl("bimodal_to_gaussian_value_and_grad", &bimodal_to_gaussian_with_grad_impl);
    m.impl("gaussian_to_bimodal_value_and_grad", &gaussian_to_bimodal_with_grad_impl);
    m.impl("mixture_to_gaussian_value_and_grad", &mixture_to_gaussian_with_grad_impl);
    m.impl("gaussian_to_mixture_value_and_grad", &gaussian_to_mixture_with_grad_impl);
}

// Autograd selects the Function::apply wrappers during the forward call.
// They attach our analytical backward formulas when gradients are needed,
// so inverse maps need no differentiation through the Newton iterations.
TORCH_LIBRARY_IMPL(imtskit_special, Autograd, m) {
    m.impl("bimodal_to_gaussian", &bimodal_to_gaussian);
    m.impl("gaussian_to_bimodal", &gaussian_to_bimodal);
    m.impl("mixture_to_gaussian", &mixture_to_gaussian);
    m.impl("gaussian_to_mixture", &gaussian_to_mixture);
    m.impl("bimodal_to_gaussian_value_and_grad", &bimodal_to_gaussian_value_and_grad);
    m.impl("gaussian_to_bimodal_value_and_grad", &gaussian_to_bimodal_value_and_grad);
    m.impl("mixture_to_gaussian_value_and_grad", &mixture_to_gaussian_value_and_grad);
    m.impl("gaussian_to_mixture_value_and_grad", &gaussian_to_mixture_value_and_grad);
}

TORCH_LIBRARY_IMPL(imtskit_special, Meta, m) {
    m.impl("bimodal_to_gaussian", &bimodal_to_gaussian_meta);
    m.impl("gaussian_to_bimodal", &gaussian_to_bimodal_meta);
    m.impl("mixture_to_gaussian", &mixture_to_gaussian_meta);
    m.impl("gaussian_to_mixture", &gaussian_to_mixture_meta);
    m.impl("bimodal_to_gaussian_value_and_grad", &bimodal_to_gaussian_with_grad_meta);
    m.impl("gaussian_to_bimodal_value_and_grad", &gaussian_to_bimodal_with_grad_meta);
    m.impl("mixture_to_gaussian_value_and_grad", &mixture_to_gaussian_with_grad_meta);
    m.impl("gaussian_to_mixture_value_and_grad", &gaussian_to_mixture_with_grad_meta);
}
} // namespace imtskit_special
