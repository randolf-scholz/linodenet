#pragma once

#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;

auto hard_bend(
    const Tensor &x,
    const Tensor &a,
    const Tensor &c,
    const Tensor &m // trailing comma
) -> Tensor;

auto inverse_softplus(const Tensor &x) -> Tensor;
} // namespace imtskit_special
