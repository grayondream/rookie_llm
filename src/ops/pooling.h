#pragma once

#include <cstdint>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct MaxPool2dParams {
    std::int64_t kernel_h{2};
    std::int64_t kernel_w{2};
    std::int64_t stride_h{2};
    std::int64_t stride_w{2};
    std::int64_t pad_h{0};
    std::int64_t pad_w{0};
};

[[nodiscard]] common::Result<tensor::Tensor> max_pool2d(const tensor::Tensor& input,
                                                        const MaxPool2dParams& params);

[[nodiscard]] common::Status max_pool2d(const tensor::Tensor& input, tensor::Tensor& out,
                                        const MaxPool2dParams& params);

}
