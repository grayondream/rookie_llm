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

Status validate_inputs(const std::vector<const Tensor*>& inputs) {
    if (inputs.empty()) {
        return Status::error(StatusCode::InvalidArgument,
                             "concat_channels: at least one input is required");
    }
    for (const Tensor* input : inputs) {
        if (input == nullptr) {
            return Status::error(StatusCode::InvalidArgument,
                                 "concat_channels: input pointer must not be null");
        }
        if (input->dtype() != tensor::kDefaultDType) {
            return Status::error(StatusCode::Unsupported,
                                 "concat_channels: only Float32 tensors are supported");
        }
        if (input->rank() != 4) {
            return Status::error(StatusCode::ShapeMismatch,
                                 "concat_channels: every input must have rank 4, got " +
                                     input->shape().to_string());
        }
        if (input->dim(1) <= 0) {
            return Status::error(StatusCode::InvalidArgument,
                                 "concat_channels: channels must be positive, got " +
                                     input->shape().to_string());
        }
    }

    const Tensor& first = *inputs.front();
    for (std::size_t index = 1; index < inputs.size(); ++index) {
        const Tensor& current = *inputs[index];
        if (first.dim(0) != current.dim(0) || first.dim(2) != current.dim(2) ||
            first.dim(3) != current.dim(3)) {
            return Status::error(StatusCode::ShapeMismatch,
                                 "concat_channels: batch/H/W must match, got " +
                                     first.shape().to_string() + " and " +
                                     current.shape().to_string());
        }
    }
    return Status::success();
}

}

common::Result<tensor::Tensor> concat_channels(const tensor::Tensor& first,
                                               const tensor::Tensor& second) {
    return concat_channels(std::vector<const Tensor*>{&first, &second});
}

common::Result<tensor::Tensor> concat_channels(
    const std::vector<const tensor::Tensor*>& inputs) {
    const Status validation = validate_inputs(inputs);
    if (!validation.ok()) {
        return validation;
    }

    const Tensor& first = *inputs.front();
    const std::size_t batch = static_cast<std::size_t>(first.dim(0));
    const std::size_t plane =
        static_cast<std::size_t>(first.dim(2)) * static_cast<std::size_t>(first.dim(3));
    std::size_t out_channels = 0;
    for (const Tensor* input : inputs) {
        out_channels += static_cast<std::size_t>(input->dim(1));
    }

    Tensor out{Shape{first.dim(0), static_cast<std::int64_t>(out_channels), first.dim(2),
                     first.dim(3)}};
    for (std::size_t n = 0; n < batch; ++n) {
        float* out_data = out.data_ptr() + n * out_channels * plane;
        std::size_t channel_offset = 0;
        for (const Tensor* input : inputs) {
            const std::size_t channels = static_cast<std::size_t>(input->dim(1));
            std::copy_n(input->data_ptr() + n * channels * plane, channels * plane,
                        out_data + channel_offset * plane);
            channel_offset += channels;
        }
    }
    return out;
}

}
