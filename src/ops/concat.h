#pragma once

#include <vector>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

[[nodiscard]] common::Result<tensor::Tensor> concat_channels(
    const tensor::Tensor& first, const tensor::Tensor& second);

[[nodiscard]] common::Result<tensor::Tensor> concat_channels(
    const std::vector<const tensor::Tensor*>& inputs);

}
