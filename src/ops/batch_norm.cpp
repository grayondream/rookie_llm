#include "ops/batch_norm.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "ops/cpu_features.h"
#if defined(ROOKIE_WITH_CPU_SIMD)
#include "ops/simd/avx2_ops.h"
#endif

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Tensor;

Status validate_vector(const Tensor& value, std::string_view name, std::int64_t channels) {
    if (value.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "batch_norm: " + std::string(name) + " dtype " +
                                 std::string(tensor::to_string(value.dtype())) +
                                 " is not supported");
    }
    if (value.rank() != 1 || value.dim(0) != channels) {
        return Status::error(StatusCode::ShapeMismatch,
                             "batch_norm: " + std::string(name) + " shape must be [" +
                                 std::to_string(channels) + "], got " +
                                 value.shape().to_string());
    }
    return Status::success();
}

Status validate_inputs(const Tensor& input, const Tensor& weight, const Tensor& bias,
                       const Tensor& running_mean, const Tensor& running_var,
                       const BatchNormParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "batch_norm: input dtype " +
                                 std::string(tensor::to_string(input.dtype())) +
                                 " is not supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "batch_norm: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "batch_norm: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    if (params.eps < 0.0F) {
        return Status::error(StatusCode::InvalidArgument,
                             "batch_norm: eps must be non-negative, got " +
                                 std::to_string(params.eps));
    }

    const std::int64_t channels = input.dim(1);
    const Status weight_status = validate_vector(weight, "weight", channels);
    if (!weight_status.ok()) {
        return weight_status;
    }
    const Status bias_status = validate_vector(bias, "bias", channels);
    if (!bias_status.ok()) {
        return bias_status;
    }
    const Status mean_status = validate_vector(running_mean, "running_mean", channels);
    if (!mean_status.ok()) {
        return mean_status;
    }
    const Status var_status = validate_vector(running_var, "running_var", channels);
    if (!var_status.ok()) {
        return var_status;
    }
    for (std::int64_t channel = 0; channel < channels; ++channel) {
        if (running_var[static_cast<std::size_t>(channel)] < 0.0F) {
            return Status::error(StatusCode::InvalidArgument,
                                 "batch_norm: running_var must be non-negative");
        }
    }
    return Status::success();
}

void batch_norm_into(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const Tensor& running_mean, const Tensor& running_var, Tensor& out,
                     const BatchNormParams& params) {
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::batch_norm_avx2(input, weight, bias, running_mean, running_var, params,
                              out);
        return;
    }
#endif
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t height = static_cast<std::size_t>(input.dim(2));
    const std::size_t width = static_cast<std::size_t>(input.dim(3));
    const std::size_t plane = height * width;

    std::vector<float> scale(channels);
    std::vector<float> shift(channels);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        scale[channel] = weight[channel] / std::sqrt(running_var[channel] + params.eps);
        shift[channel] = bias[channel] - running_mean[channel] * scale[channel];
    }

    const float* input_data = input.data_ptr();
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const std::size_t base = (n * channels + channel) * plane;
            for (std::size_t index = 0; index < plane; ++index) {
                out_data[base + index] = input_data[base + index] * scale[channel] +
                                         shift[channel];
            }
        }
    }
}

}

common::Result<tensor::Tensor> batch_norm(const tensor::Tensor& input,
                                          const tensor::Tensor& weight,
                                          const tensor::Tensor& bias,
                                          const tensor::Tensor& running_mean,
                                          const tensor::Tensor& running_var,
                                          const BatchNormParams& params) {
    const Status validation =
        validate_inputs(input, weight, bias, running_mean, running_var, params);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{input.shape()};
    batch_norm_into(input, weight, bias, running_mean, running_var, out, params);
    return out;
}

common::Status batch_norm(const tensor::Tensor& input, const tensor::Tensor& weight,
                          const tensor::Tensor& bias, const tensor::Tensor& running_mean,
                          const tensor::Tensor& running_var, tensor::Tensor& out,
                          const BatchNormParams& params) {
    const Status validation =
        validate_inputs(input, weight, bias, running_mean, running_var, params);
    if (!validation.ok()) {
        return validation;
    }
    if (&out == &input || &out == &weight || &out == &bias || &out == &running_mean ||
        &out == &running_var) {
        return Status::error(StatusCode::InvalidArgument,
                             "batch_norm: output tensor must not alias an input");
    }
    if (out.shape() != input.shape()) {
        return Status::error(StatusCode::ShapeMismatch,
                             "batch_norm: output shape must be " + input.shape().to_string() +
                                 ", got " + out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "batch_norm: output dtype " +
                                 std::string(tensor::to_string(out.dtype())) +
                                 " is not supported");
    }

    batch_norm_into(input, weight, bias, running_mean, running_var, out, params);
    return Status::success();
}

}
