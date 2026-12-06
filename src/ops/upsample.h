#pragma once

#include <cstdint>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct UpsampleParams {
    std::int64_t scale_h{2};
    std::int64_t scale_w{2};
};

[[nodiscard]] common::Result<tensor::Tensor> upsample(const tensor::Tensor& input,
                                                      const UpsampleParams& params);

[[nodiscard]] common::Status upsample(const tensor::Tensor& input, tensor::Tensor& out,
                                      const UpsampleParams& params);

}
