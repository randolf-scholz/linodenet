#pragma once

#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;
using torch::optional;

auto spectral_norm_meta(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    int64_t maxiter = 2048,
    double atol = 1e-6,
    double rtol = 1e-6
) -> Tensor;

auto spectral_norm(
    const Tensor &A,
    const optional<Tensor> &u0,
    const optional<Tensor> &v0,
    int64_t maxiter = 2048,
    double atol = 1e-6,
    double rtol = 1e-6
) -> Tensor;
} // namespace imtskit_special
