#pragma once

#include <optional>
#include <tuple>

#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;
using torch::optional;

auto singular_triplet(
    const Tensor &A,
    const optional<Tensor> &u0 = std::nullopt,
    const optional<Tensor> &v0 = std::nullopt,
    int64_t maxiter = 2048,
    double atol = 1e-6,
    double rtol = 1e-6
) -> std::tuple<Tensor, Tensor, Tensor>;

auto spectral_norm(
    const Tensor &A,
    const optional<Tensor> &u0 = std::nullopt,
    const optional<Tensor> &v0 = std::nullopt,
    int64_t maxiter = 2048,
    double atol = 1e-6,
    double rtol = 1e-6
) -> Tensor;
} // namespace imtskit_special
