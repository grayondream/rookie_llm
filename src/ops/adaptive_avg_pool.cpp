#include "ops/adaptive_avg_pool.h"

#include <cstddef>
#include <string>
#include <vector>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const AdaptiveAvgPool2dParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "adaptive_avg_pool2d: only Float32 tensors are supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "adaptive_avg_pool2d: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "adaptive_avg_pool2d: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    if (params.out_h <= 0 || params.out_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "adaptive_avg_pool2d: output size must be positive, got [" +
                                 std::to_string(params.out_h) + ", " +
                                 std::to_string(params.out_w) + "]");
    }
    return Status::success();
}

struct Window {
    std::size_t begin;
    std::size_t end;
};

std::vector<Window> windows(std::int64_t input_size, std::int64_t output_size) {
    std::vector<Window> result(static_cast<std::size_t>(output_size));
    for (std::int64_t output = 0; output < output_size; ++output) {
        const std::int64_t begin = output * input_size / output_size;
        const std::int64_t end = (output + 1) * input_size / output_size +
                                 (((output + 1) * input_size) % output_size == 0 ? 0 : 1);
        result[static_cast<std::size_t>(output)] =
            Window{static_cast<std::size_t>(begin), static_cast<std::size_t>(end)};
    }
    return result;
}

}

common::Result<tensor::Tensor> adaptive_avg_pool2d(
    const tensor::Tensor& input, const AdaptiveAvgPool2dParams& params) {
    const Status validation = validate_inputs(input, params);
    if (!validation.ok()) {
        return validation;
    }

    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_h = static_cast<std::size_t>(params.out_h);
    const std::size_t out_w = static_cast<std::size_t>(params.out_w);
    const std::vector<Window> rows = windows(input.dim(2), params.out_h);
    const std::vector<Window> columns = windows(input.dim(3), params.out_w);
    const float* input_data = input.data_ptr();

    Tensor out{Shape{input.dim(0), input.dim(1), params.out_h, params.out_w}};
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const float* plane = input_data + (n * channels + channel) * in_h * in_w;
            float* output_plane = out_data + (n * channels + channel) * out_h * out_w;
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const Window row = rows[oh];
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const Window column = columns[ow];
                    double sum = 0.0;
                    for (std::size_t ih = row.begin; ih < row.end; ++ih) {
                        for (std::size_t iw = column.begin; iw < column.end; ++iw) {
                            sum += static_cast<double>(plane[ih * in_w + iw]);
                        }
                    }
                    const std::size_t count = (row.end - row.begin) *
                                              (column.end - column.begin);
                    output_plane[oh * out_w + ow] =
                        static_cast<float>(sum / static_cast<double>(count));
                }
            }
        }
    }
    return out;
}

}
