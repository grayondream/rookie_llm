#include "ops/resize.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

Status validate_inputs(const Tensor& input, const ResizeBilinearParams& params) {
    if (input.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "resize_bilinear: only Float32 tensors are supported");
    }
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "resize_bilinear: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) <= 0 || input.dim(2) <= 0 || input.dim(3) <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "resize_bilinear: input must have positive C/H/W, got " +
                                 input.shape().to_string());
    }
    if (params.out_h <= 0 || params.out_w <= 0) {
        return Status::error(StatusCode::InvalidArgument,
                             "resize_bilinear: output size must be positive, got [" +
                                 std::to_string(params.out_h) + ", " +
                                 std::to_string(params.out_w) + "]");
    }
    return Status::success();
}

struct SourceIndex {
    std::size_t lower;
    std::size_t upper;
    float weight;
};

std::vector<SourceIndex> source_indices(std::int64_t input_size, std::int64_t output_size) {
    std::vector<SourceIndex> indices(static_cast<std::size_t>(output_size));
    const double scale = static_cast<double>(input_size) / static_cast<double>(output_size);
    for (std::int64_t output = 0; output < output_size; ++output) {
        double source = (static_cast<double>(output) + 0.5) * scale - 0.5;
        if (source < 0.0) {
            source = 0.0;
        }
        const auto lower = static_cast<std::size_t>(std::floor(source));
        std::size_t upper = lower + 1;
        if (upper >= static_cast<std::size_t>(input_size)) {
            upper = static_cast<std::size_t>(input_size) - 1;
        }
        indices[static_cast<std::size_t>(output)] =
            SourceIndex{lower, upper, static_cast<float>(source - std::floor(source))};
    }
    return indices;
}

}

common::Result<tensor::Tensor> resize_bilinear(const tensor::Tensor& input,
                                               const ResizeBilinearParams& params) {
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
    const std::vector<SourceIndex> rows = source_indices(input.dim(2), params.out_h);
    const std::vector<SourceIndex> columns = source_indices(input.dim(3), params.out_w);
    const float* input_data = input.data_ptr();

    Tensor out{Shape{input.dim(0), input.dim(1), params.out_h, params.out_w}};
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const float* plane = input_data + (n * channels + channel) * in_h * in_w;
            float* output_plane = out_data + (n * channels + channel) * out_h * out_w;
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const SourceIndex row = rows[oh];
                const float* row0 = plane + row.lower * in_w;
                const float* row1 = plane + row.upper * in_w;
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    const SourceIndex column = columns[ow];
                    const float top = row0[column.lower] +
                                      (row0[column.upper] - row0[column.lower]) *
                                          column.weight;
                    const float bottom = row1[column.lower] +
                                         (row1[column.upper] - row1[column.lower]) *
                                             column.weight;
                    output_plane[oh * out_w + ow] =
                        top + (bottom - top) * row.weight;
                }
            }
        }
    }
    return out;
}

}
