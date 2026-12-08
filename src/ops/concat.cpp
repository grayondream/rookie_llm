#include "ops/concat.h"

#include <algorithm>
#include <cstddef>
#include <string>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& first, const Tensor& second) {
    if (first.dtype() != tensor::kDefaultDType || second.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "concat_channels: only Float32 tensors are supported");
    }
    if (first.rank() != 4 || second.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "concat_channels: both inputs must have rank 4, got " +
                                 first.shape().to_string() + " and " +
                                 second.shape().to_string());
    }
    if (first.dim(0) != second.dim(0) || first.dim(2) != second.dim(2) ||
        first.dim(3) != second.dim(3)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "concat_channels: batch/H/W must match, got " +
                                 first.shape().to_string() + " and " +
                                 second.shape().to_string());
    }
    if (first.dim(1) <= 0 || second.dim(1) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "concat_channels: channels must be positive, got " +
                                 first.shape().to_string() + " and " +
                                 second.shape().to_string());
    }
    return Status::success();
}

}

common::Result<tensor::Tensor> concat_channels(const tensor::Tensor& first,
                                               const tensor::Tensor& second) {
    const Status validation = validate_inputs(first, second);
    if (!validation.ok()) {
        return validation;
    }

    const std::size_t batch = static_cast<std::size_t>(first.dim(0));
    const std::size_t first_channels = static_cast<std::size_t>(first.dim(1));
    const std::size_t second_channels = static_cast<std::size_t>(second.dim(1));
    const std::size_t plane =
        static_cast<std::size_t>(first.dim(2)) * static_cast<std::size_t>(first.dim(3));
    const std::size_t out_channels = first_channels + second_channels;

    Tensor out{Shape{first.dim(0), first.dim(1) + second.dim(1), first.dim(2),
                     first.dim(3)}};
    for (std::size_t n = 0; n < batch; ++n) {
        float* out_data = out.data_ptr() + n * out_channels * plane;
        std::copy_n(first.data_ptr() + n * first_channels * plane, first_channels * plane,
                    out_data);
        std::copy_n(second.data_ptr() + n * second_channels * plane,
                    second_channels * plane, out_data + first_channels * plane);
    }
    return out;
}

}
