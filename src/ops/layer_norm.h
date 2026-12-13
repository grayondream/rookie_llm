#pragma once

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct LayerNormParams {
    float eps{1e-6F};
};

[[nodiscard]] common::Result<tensor::Tensor> layer_norm(
    const tensor::Tensor& input, const tensor::Tensor& weight,
    const tensor::Tensor& bias, const LayerNormParams& params);

}
