#include "ops/layer_norm.h"

#include <cmath>
#include <cstddef>
#include <string>

#include "ops/cpu_features.h"
#if defined(ROOKIE_WITH_CPU_SIMD)
#include "ops/simd/avx2_ops.h"
#endif

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const LayerNormParams& params) {
    if (input.dtype() != tensor::kDefaultDType || weight.dtype() != tensor::kDefaultDType ||
        bias.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "layer_norm: only Float32 tensors are supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "layer_norm: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "layer_norm: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    const std::int64_t channels = input.dim(1);
    if (weight.rank() != 1 || weight.dim(0) != channels) {
        return Status::error(StatusCode::ShapeMismatch,
                             "layer_norm: weight shape must be [" +
                                 std::to_string(channels) + "], got " +
                                 weight.shape().to_string());
    }
    if (bias.rank() != 1 || bias.dim(0) != channels) {
        return Status::error(StatusCode::ShapeMismatch,
                             "layer_norm: bias shape must be [" +
                                 std::to_string(channels) + "], got " +
                                 bias.shape().to_string());
    }
    if (!std::isfinite(params.eps) || params.eps < 0.0F) {
        return Status::error(StatusCode::InvalidArgument,
                             "layer_norm: eps must be finite and non-negative");
    }
    return Status::success();
}

}

common::Result<tensor::Tensor> layer_norm(const tensor::Tensor& input,
                                          const tensor::Tensor& weight,
                                          const tensor::Tensor& bias,
                                          const LayerNormParams& params) {
    const Status validation = validate_inputs(input, weight, bias, params);
    if (!validation.ok()) {
        return validation;
    }

    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t height = static_cast<std::size_t>(input.dim(2));
    const std::size_t width = static_cast<std::size_t>(input.dim(3));
    const std::size_t pixel_count = height * width;
    const double inverse_channels = 1.0 / static_cast<double>(channels);
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.data_ptr();

    Tensor out{input.shape()};
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::layer_norm_avx2(input, weight, bias, params, out);
        return out;
    }
#endif
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        const std::size_t batch_offset = n * channels * pixel_count;
        for (std::size_t pixel = 0; pixel < pixel_count; ++pixel) {
            double sum = 0.0;
            double sum_squares = 0.0;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const double value =
                    static_cast<double>(input_data[batch_offset + channel * pixel_count + pixel]);
                sum += value;
                sum_squares += value * value;
            }
            const double mean = sum * inverse_channels;
            double variance = sum_squares * inverse_channels - mean * mean;
            if (variance < 0.0) {
                variance = 0.0;
            }
            const float inverse_std =
                1.0F / std::sqrt(static_cast<float>(variance) + params.eps);
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t index = batch_offset + channel * pixel_count + pixel;
                out_data[index] =
                    (input_data[index] - static_cast<float>(mean)) * inverse_std *
                        weight_data[channel] +
                    bias_data[channel];
            }
        }
    }
    return out;
}

}
