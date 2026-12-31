#pragma once

#include <torch/torch.h>

namespace imtskit_special {
using torch::Tensor;

auto matrix_log(const Tensor &x) -> Tensor;

auto principal_eigenvector3(const Tensor &A) -> Tensor;
} // namespace imtskit_special
