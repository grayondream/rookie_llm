#pragma once

#include <cstdint>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct Conv2dParams {
    std::int64_t stride_h{1};
    std::int64_t stride_w{1};
    std::int64_t pad_h{0};
    std::int64_t pad_w{0};
    std::int64_t groups{1};
};

[[nodiscard]] common::Result<tensor::Tensor> conv2d(const tensor::Tensor& input,
                                                    const tensor::Tensor& weight,
                                                    const tensor::Tensor& bias,
                                                    const Conv2dParams& params);

[[nodiscard]] common::Status conv2d(const tensor::Tensor& input, const tensor::Tensor& weight,
                                    const tensor::Tensor& bias, tensor::Tensor& out,
                                    const Conv2dParams& params);

}
