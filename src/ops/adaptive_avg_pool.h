#pragma once

#include <cstdint>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct AdaptiveAvgPool2dParams {
    std::int64_t out_h{1};
    std::int64_t out_w{1};
};

[[nodiscard]] common::Result<tensor::Tensor> adaptive_avg_pool2d(
    const tensor::Tensor& input, const AdaptiveAvgPool2dParams& params);

}
