#include "ops/conv_transpose2d.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const ConvTranspose2dParams& params) {
    if (input.dtype() != tensor::kDefaultDType ||
        weight.dtype() != tensor::kDefaultDType ||
        bias.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv_transpose2d: only float32 tensors are supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv_transpose2d: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (weight.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv_transpose2d: weight rank must be 4, got " +
                                 weight.shape().to_string());
    }
    if (input.dim(1) != weight.dim(0)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv_transpose2d: input channels " +
                                 std::to_string(input.dim(1)) +
                                 " must match weight input channels " +
                                 std::to_string(weight.dim(0)));
    }
    if (input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: input H/W must be positive, got " +
                                 input.shape().to_string());
    }
    if (weight.dim(1) <= 0 || weight.dim(2) <= 0 || weight.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: weight O/KH/KW must be positive, got " +
                                 weight.shape().to_string());
    }
    if (params.stride_h <= 0 || params.stride_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: stride must be positive");
    }
    if (params.pad_h < 0 || params.pad_w < 0 || params.output_pad_h < 0 ||
        params.output_pad_w < 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: padding must be non-negative");
    }
    if (params.output_pad_h >= params.stride_h ||
        params.output_pad_w >= params.stride_w) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: output padding must be smaller than stride");
    }
    const std::int64_t bias_size = bias.numel();
    if (bias_size != 0 && bias_size != weight.dim(1)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv_transpose2d: bias must be empty or have " +
                                 std::to_string(weight.dim(1)) + " values, got " +
                                 bias.shape().to_string());
    }
    return Status::success();
}

Shape output_shape(const Tensor& input, const Tensor& weight,
                   const ConvTranspose2dParams& params) {
    const std::int64_t out_h =
        (input.dim(2) - 1) * params.stride_h - 2 * params.pad_h + weight.dim(2) +
        params.output_pad_h;
    const std::int64_t out_w =
        (input.dim(3) - 1) * params.stride_w - 2 * params.pad_w + weight.dim(3) +
        params.output_pad_w;
    return Shape{input.dim(0), weight.dim(1), out_h, out_w};
}

void conv_transpose2d_into(const Tensor& input, const Tensor& weight, const Tensor& bias,
                           Tensor& out, const ConvTranspose2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_channels = static_cast<std::size_t>(out.dim(1));
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const std::size_t kernel_h = static_cast<std::size_t>(weight.dim(2));
    const std::size_t kernel_w = static_cast<std::size_t>(weight.dim(3));
    const std::size_t stride_h = static_cast<std::size_t>(params.stride_h);
    const std::size_t stride_w = static_cast<std::size_t>(params.stride_w);
    const std::size_t pad_h = static_cast<std::size_t>(params.pad_h);
    const std::size_t pad_w = static_cast<std::size_t>(params.pad_w);
    const bool has_bias = bias.numel() != 0;
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = has_bias ? bias.data_ptr() : nullptr;
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < out_channels; ++oc) {
            const float bias_value = has_bias ? bias_data[oc] : 0.0F;
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    out_data[((n * out_channels + oc) * out_h + oh) * out_w + ow] =
                        bias_value;
                }
            }
        }
    }

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t ic = 0; ic < in_channels; ++ic) {
            for (std::size_t ih = 0; ih < in_h; ++ih) {
                for (std::size_t iw = 0; iw < in_w; ++iw) {
                    const float input_value =
                        input_data[((n * in_channels + ic) * in_h + ih) * in_w + iw];
                    for (std::size_t oc = 0; oc < out_channels; ++oc) {
                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const std::size_t oh_unchecked =
                                ih * stride_h + kh;
                            if (oh_unchecked < pad_h) {
                                continue;
                            }
                            const std::size_t oh = oh_unchecked - pad_h;
                            if (oh >= out_h) {
                                continue;
                            }
                            for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                const std::size_t ow_unchecked =
                                    iw * stride_w + kw;
                                if (ow_unchecked < pad_w) {
                                    continue;
                                }
                                const std::size_t ow = ow_unchecked - pad_w;
                                if (ow >= out_w) {
                                    continue;
                                }
                                const float weight_value =
                                    weight_data[((ic * out_channels + oc) * kernel_h + kh) *
                                                    kernel_w +
                                                kw];
                                out_data[((n * out_channels + oc) * out_h + oh) * out_w +
                                         ow] += input_value * weight_value;
                            }
                        }
                    }
                }
            }
        }
    }
}

}

common::Result<tensor::Tensor> conv_transpose2d(const tensor::Tensor& input,
                                                const tensor::Tensor& weight,
                                                const tensor::Tensor& bias,
                                                const ConvTranspose2dParams& params) {
    const Status validation = validate_inputs(input, weight, bias, params);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{output_shape(input, weight, params)};
    if (out.dim(2) <= 0 || out.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: output H/W must be positive, got " +
                                 out.shape().to_string());
    }
    conv_transpose2d_into(input, weight, bias, out, params);
    return out;
}

common::Status conv_transpose2d(const tensor::Tensor& input, const tensor::Tensor& weight,
                                const tensor::Tensor& bias, tensor::Tensor& out,
                                const ConvTranspose2dParams& params) {
    const Status validation = validate_inputs(input, weight, bias, params);
    if (!validation.ok()) {
        return validation;
    }
    if (&out == &input || &out == &weight || &out == &bias) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv_transpose2d: output tensor must not alias an input");
    }

    const Shape expected = output_shape(input, weight, params);
    if (out.shape() != expected) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv_transpose2d: output shape must be " +
                                 expected.to_string() + ", got " +
                                 out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv_transpose2d: only float32 output is supported");
    }

    conv_transpose2d_into(input, weight, bias, out, params);
    return Status::success();
}

}
