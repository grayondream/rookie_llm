#pragma once

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct BatchNormParams {
    float eps{1e-5F};
};

[[nodiscard]] common::Result<tensor::Tensor> batch_norm(
    const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias,
    const tensor::Tensor& running_mean, const tensor::Tensor& running_var,
    const BatchNormParams& params);

[[nodiscard]] common::Status batch_norm(
    const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias,
    const tensor::Tensor& running_mean, const tensor::Tensor& running_var,
    tensor::Tensor& out, const BatchNormParams& params);

}
