#pragma once

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

[[nodiscard]] common::Result<tensor::Tensor> relu(const tensor::Tensor& input);

[[nodiscard]] common::Result<tensor::Tensor> gelu(const tensor::Tensor& input);

}
