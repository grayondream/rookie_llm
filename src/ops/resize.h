#pragma once

#include <cstdint>

#include "common/result.h"
#include "common/status.h"
#include "tensor/tensor.h"

namespace rookie::ops {

struct ResizeBilinearParams {
    std::int64_t out_h{1};
    std::int64_t out_w{1};
};

[[nodiscard]] common::Result<tensor::Tensor> resize_bilinear(
    const tensor::Tensor& input, const ResizeBilinearParams& params);

}
