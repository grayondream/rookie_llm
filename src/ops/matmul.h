#pragma once

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

[[nodiscard]] common::Result<tensor::Tensor> matmul(const tensor::Tensor& lhs,
                                                    const tensor::Tensor& rhs);

[[nodiscard]] common::Status matmul(const tensor::Tensor& lhs, const tensor::Tensor& rhs,
                                    tensor::Tensor& out);

}
