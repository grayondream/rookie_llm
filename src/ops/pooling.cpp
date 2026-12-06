#include "ops/pooling.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const MaxPool2dParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "max_pool2d: input dtype " +
                                 std::string(tensor::to_string(input.dtype())) +
                                 " is not supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "max_pool2d: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (params.kernel_h <= 0 || params.kernel_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: kernel must be positive, got [" +
                                 std::to_string(params.kernel_h) + ", " +
                                 std::to_string(params.kernel_w) + "]");
    }
    if (params.stride_h <= 0 || params.stride_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: stride must be positive, got [" +
                                 std::to_string(params.stride_h) + ", " +
                                 std::to_string(params.stride_w) + "]");
    }
    if (params.pad_h < 0 || params.pad_w < 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: padding must be non-negative, got [" +
                                 std::to_string(params.pad_h) + ", " +
                                 std::to_string(params.pad_w) + "]");
    }
    if (params.pad_h * 2 > params.kernel_h || params.pad_w * 2 > params.kernel_w) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: padding [" + std::to_string(params.pad_h) + ", " +
                                 std::to_string(params.pad_w) +
                                 "] must be at most half of kernel [" +
                                 std::to_string(params.kernel_h) + ", " +
                                 std::to_string(params.kernel_w) + "]");
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    const std::int64_t padded_h = input.dim(2) + 2 * params.pad_h;
    const std::int64_t padded_w = input.dim(3) + 2 * params.pad_w;
    if (padded_h < params.kernel_h || padded_w < params.kernel_w) {
        return Status::error(StatusCode::ShapeMismatch,
                             "max_pool2d: kernel is larger than padded input");
    }
    return Status::success();
}

Shape output_shape(const Tensor& input, const MaxPool2dParams& params) {
    const std::int64_t out_h =
        (input.dim(2) + 2 * params.pad_h - params.kernel_h) / params.stride_h + 1;
    const std::int64_t out_w =
        (input.dim(3) + 2 * params.pad_w - params.kernel_w) / params.stride_w + 1;
    return Shape{input.dim(0), input.dim(1), out_h, out_w};
}

void max_pool2d_into(const Tensor& input, Tensor& out, const MaxPool2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t kernel_h = static_cast<std::size_t>(params.kernel_h);
    const std::size_t kernel_w = static_cast<std::size_t>(params.kernel_w);
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const float* input_data = input.data_ptr();
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const std::int64_t start_h =
                    static_cast<std::int64_t>(oh) * params.stride_h - params.pad_h;
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const std::int64_t start_w =
                        static_cast<std::int64_t>(ow) * params.stride_w - params.pad_w;
                    bool has_value = false;
                    float maximum = 0.0F;
                    for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                        const std::int64_t ih = start_h + static_cast<std::int64_t>(kh);
                        if (ih < 0 || ih >= static_cast<std::int64_t>(in_h)) {
                            continue;
                        }
                        for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                            const std::int64_t iw = start_w + static_cast<std::int64_t>(kw);
                            if (iw < 0 || iw >= static_cast<std::int64_t>(in_w)) {
                                continue;
                            }
                            const float value =
                                input_data[((n * channels + c) * in_h +
                                            static_cast<std::size_t>(ih)) *
                                               in_w +
                                           static_cast<std::size_t>(iw)];
                            if (!has_value || value > maximum) {
                                maximum = value;
                                has_value = true;
                            }
                        }
                    }
                    out_data[((n * channels + c) * out_h + oh) * out_w + ow] = maximum;
                }
            }
        }
    }
}

}

common::Result<tensor::Tensor> max_pool2d(const tensor::Tensor& input,
                                          const MaxPool2dParams& params) {
    const Status validation = validate_inputs(input, params);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{output_shape(input, params)};
    max_pool2d_into(input, out, params);
    return out;
}

common::Status max_pool2d(const tensor::Tensor& input, tensor::Tensor& out,
                          const MaxPool2dParams& params) {
    const Status validation = validate_inputs(input, params);
    if (!validation.ok()) {
        return validation;
    }
    if (&out == &input) {
        return Status::error(StatusCode::InvalidArgument,
                             "max_pool2d: output tensor must not alias the input");
    }

    const Shape expected = output_shape(input, params);
    if (out.shape() != expected) {
        return Status::error(StatusCode::ShapeMismatch,
                             "max_pool2d: output shape must be " + expected.to_string() +
                                 ", got " + out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "max_pool2d: output dtype " +
                                 std::string(tensor::to_string(out.dtype())) +
                                 " is not supported");
    }

    max_pool2d_into(input, out, params);
    return Status::success();
}

}
