#include "ops/upsample.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const UpsampleParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "upsample: input dtype " +
                                 std::string(tensor::to_string(input.dtype())) +
                                 " is not supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "upsample: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (params.scale_h <= 0 || params.scale_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "upsample: scale must be positive, got [" +
                                 std::to_string(params.scale_h) + ", " +
                                 std::to_string(params.scale_w) + "]");
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "upsample: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    return Status::success();
}

Shape output_shape(const Tensor& input, const UpsampleParams& params) {
    return Shape{input.dim(0), input.dim(1), input.dim(2) * params.scale_h,
                 input.dim(3) * params.scale_w};
}

void upsample_into(const Tensor& input, Tensor& out, const UpsampleParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const std::size_t scale_h = static_cast<std::size_t>(params.scale_h);
    const std::size_t scale_w = static_cast<std::size_t>(params.scale_w);
    const float* input_data = input.data_ptr();
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const std::size_t ih = oh / scale_h;
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const std::size_t iw = ow / scale_w;
                    out_data[((n * channels + c) * out_h + oh) * out_w + ow] =
                        input_data[((n * channels + c) * in_h + ih) * in_w + iw];
                }
            }
        }
    }
}

}

common::Result<tensor::Tensor> upsample(const tensor::Tensor& input,
                                        const UpsampleParams& params) {
    const Status validation = validate_inputs(input, params);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{output_shape(input, params)};
    upsample_into(input, out, params);
    return out;
}

common::Status upsample(const tensor::Tensor& input, tensor::Tensor& out,
                        const UpsampleParams& params) {
    const Status validation = validate_inputs(input, params);
    if (!validation.ok()) {
        return validation;
    }
    if (&out == &input) {
        return Status::error(StatusCode::InvalidArgument,
                             "upsample: output tensor must not alias the input");
    }

    const Shape expected = output_shape(input, params);
    if (out.shape() != expected) {
        return Status::error(StatusCode::ShapeMismatch,
                             "upsample: output shape must be " + expected.to_string() +
                                 ", got " + out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "upsample: output dtype " +
                                 std::string(tensor::to_string(out.dtype())) +
                                 " is not supported");
    }

    upsample_into(input, out, params);
    return Status::success();
}

}
