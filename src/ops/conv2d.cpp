#include "ops/conv2d.h"

#include <cstddef>
#include <cstdint>
#include <string>

#include "ops/cpu_features.h"
#if defined(ROOKIE_WITH_CPU_SIMD)
#include "ops/simd/avx2_ops.h"
#endif

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const Conv2dParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv2d: input dtype " +
                                 std::string(tensor::to_string(input.dtype())) +
                                 " is not supported");
    }
    if (weight.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv2d: weight dtype " +
                                 std::string(tensor::to_string(weight.dtype())) +
                                 " is not supported");
    }
    if (bias.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv2d: bias dtype " +
                                 std::string(tensor::to_string(bias.dtype())) +
                                 " is not supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: input rank must be 4, got " + input.shape().to_string());
    }
    if (weight.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: weight rank must be 4, got " + weight.shape().to_string());
    }
    if (params.stride_h <= 0 || params.stride_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: stride must be positive, got [" +
                                 std::to_string(params.stride_h) + ", " +
                                 std::to_string(params.stride_w) + "]");
    }
    if (params.pad_h < 0 || params.pad_w < 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: padding must be non-negative, got [" +
                                 std::to_string(params.pad_h) + ", " +
                                 std::to_string(params.pad_w) + "]");
    }
    if (params.groups <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: groups must be positive, got " +
                                 std::to_string(params.groups));
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    if (weight.dim(0) <= 0 || weight.dim(1) <= 0 || weight.dim(2) <= 0 ||
        weight.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: weight must have positive O/C/KH/KW, got " +
                                 weight.shape().to_string());
    }
    if (weight.dim(0) % params.groups != 0) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: output channels " + std::to_string(weight.dim(0)) +
                                 " must be divisible by groups " +
                                 std::to_string(params.groups));
    }
    if (input.dim(1) % params.groups != 0) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: input channels " + std::to_string(input.dim(1)) +
                                 " must be divisible by groups " +
                                 std::to_string(params.groups));
    }
    if (input.dim(1) / params.groups != weight.dim(1)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: input channels per group " +
                                 std::to_string(input.dim(1) / params.groups) +
                                 " do not match weight channels " +
                                 std::to_string(weight.dim(1)));
    }
    if (bias.empty()) {
        if (bias.rank() != 1 || bias.dim(0) != 0) {
            return Status::error(StatusCode::ShapeMismatch,
                                 "conv2d: empty bias must have shape [0], got " +
                                     bias.shape().to_string());
        }
    } else if (bias.rank() != 1 || bias.dim(0) != weight.dim(0)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: bias shape must be [" +
                                 std::to_string(weight.dim(0)) + "], got " +
                                 bias.shape().to_string());
    }
    const std::int64_t padded_h = input.dim(2) + 2 * params.pad_h;
    const std::int64_t padded_w = input.dim(3) + 2 * params.pad_w;
    if (padded_h < weight.dim(2) || padded_w < weight.dim(3)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: kernel " + weight.shape().to_string() +
                                 " is larger than padded input [" +
                                 std::to_string(input.dim(2) + 2 * params.pad_h) + ", " +
                                 std::to_string(input.dim(3) + 2 * params.pad_w) + "]");
    }
    return Status::success();
}

Shape output_shape(const Tensor& input, const Tensor& weight, const Conv2dParams& params) {
    const std::int64_t out_h =
        (input.dim(2) + 2 * params.pad_h - weight.dim(2)) / params.stride_h + 1;
    const std::int64_t out_w =
        (input.dim(3) + 2 * params.pad_w - weight.dim(3)) / params.stride_w + 1;
    return Shape{input.dim(0), weight.dim(0), out_h, out_w};
}

void conv2d_into(const Tensor& input, const Tensor& weight, const Tensor& bias, Tensor& out,
                 const Conv2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_channels = static_cast<std::size_t>(weight.dim(0));
    const std::size_t groups = static_cast<std::size_t>(params.groups);
    const std::size_t in_channels_per_group = in_channels / groups;
    const std::size_t out_channels_per_group = out_channels / groups;
    const std::size_t kernel_h = static_cast<std::size_t>(weight.dim(2));
    const std::size_t kernel_w = static_cast<std::size_t>(weight.dim(3));
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < out_channels; ++oc) {
            const std::size_t group = oc / out_channels_per_group;
            const std::size_t input_channel_base = group * in_channels_per_group;
            const float base = bias_data == nullptr ? 0.0F : bias_data[oc];
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const std::int64_t start_h =
                    static_cast<std::int64_t>(oh) * params.stride_h - params.pad_h;
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const std::int64_t start_w =
                        static_cast<std::int64_t>(ow) * params.stride_w - params.pad_w;
                    float sum = base;
                    for (std::size_t local_ic = 0; local_ic < in_channels_per_group;
                         ++local_ic) {
                        const std::size_t ic = input_channel_base + local_ic;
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
                                const std::size_t input_index =
                                    ((n * in_channels + ic) * in_h +
                                     static_cast<std::size_t>(ih)) *
                                        in_w +
                                    static_cast<std::size_t>(iw);
                                const std::size_t weight_index =
                                    ((oc * in_channels_per_group + local_ic) * kernel_h + kh) *
                                        kernel_w +
                                    kw;
                                sum += input_data[input_index] * weight_data[weight_index];
                            }
                        }
                    }
                    out_data[((n * out_channels + oc) * out_h + oh) * out_w + ow] = sum;
                }
            }
        }
    }
}

void run_conv2d_into(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     Tensor& out, const Conv2dParams& params) {
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available() && params.stride_w == 1) {
        simd::conv2d_avx2(input, weight, bias, out, params);
        return;
    }
#endif
    conv2d_into(input, weight, bias, out, params);
}

}

common::Result<tensor::Tensor> conv2d(const tensor::Tensor& input,
                                      const tensor::Tensor& weight,
                                      const tensor::Tensor& bias,
                                      const Conv2dParams& params) {
    const Status validation = validate_inputs(input, weight, bias, params);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{output_shape(input, weight, params)};
    run_conv2d_into(input, weight, bias, out, params);
    return out;
}

common::Status conv2d(const tensor::Tensor& input, const tensor::Tensor& weight,
                      const tensor::Tensor& bias, tensor::Tensor& out,
                      const Conv2dParams& params) {
    const Status validation = validate_inputs(input, weight, bias, params);
    if (!validation.ok()) {
        return validation;
    }
    if (&out == &input || &out == &weight || &out == &bias) {
        return Status::error(StatusCode::InvalidArgument,
                             "conv2d: output tensor must not alias an input");
    }

    const Shape expected = output_shape(input, weight, params);
    if (out.shape() != expected) {
        return Status::error(StatusCode::ShapeMismatch,
                             "conv2d: output shape must be " + expected.to_string() + ", got " +
                                 out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "conv2d: output dtype " +
                                 std::string(tensor::to_string(out.dtype())) +
                                 " is not supported");
    }

    run_conv2d_into(input, weight, bias, out, params);
    return Status::success();
}

}
