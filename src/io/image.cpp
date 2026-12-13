#include "io/image.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

#include "common/status.h"
#include "tensor/shape.h"

namespace rookie::io {
namespace {

constexpr float kByteScale = 1.0F / 255.0F;

float sigmoid(float value) {
    if (value >= 0.0F) {
        const float exponential = std::exp(-value);
        return 1.0F / (1.0F + exponential);
    }
    const float exponential = std::exp(value);
    return exponential / (1.0F + exponential);
}

}

common::Result<tensor::Tensor> rgb8_to_tensor(std::span<const std::uint8_t> rgb,
                                               int height, int width,
                                               ImageNormalization normalization) {
    if (height <= 0 || width <= 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "image height and width must be positive");
    }
    for (int channel = 0; channel < kRgbChannels; ++channel) {
        const auto index = static_cast<std::size_t>(channel);
        if (!std::isfinite(normalization.mean[index]) ||
            !std::isfinite(normalization.std[index]) ||
            normalization.std[index] <= 0.0F) {
            return common::Status::error(
                common::StatusCode::InvalidArgument,
                "normalization mean/std must be finite and std must be positive");
        }
    }

    const auto rows = static_cast<std::size_t>(height);
    const auto columns = static_cast<std::size_t>(width);
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (rows > kMax / columns) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "image dimensions overflow");
    }
    const std::size_t pixel_count = rows * columns;
    if (pixel_count > kMax / static_cast<std::size_t>(kRgbChannels)) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "image dimensions overflow");
    }
    const std::size_t expected_bytes = pixel_count * static_cast<std::size_t>(kRgbChannels);
    if (rgb.size() != expected_bytes) {
        return common::Status::error(
            common::StatusCode::InvalidArgument,
            "RGB byte count does not match image dimensions: expected " +
                std::to_string(expected_bytes) + ", got " + std::to_string(rgb.size()));
    }

    tensor::Tensor output{tensor::Shape{1, kRgbChannels, height, width}};
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t source = (row * columns + column) *
                                       static_cast<std::size_t>(kRgbChannels);
            for (int channel = 0; channel < kRgbChannels; ++channel) {
                const auto channel_index = static_cast<std::size_t>(channel);
                const float value =
                    static_cast<float>(rgb[source + channel_index]) * kByteScale;
                output(0, channel, static_cast<std::int64_t>(row),
                       static_cast<std::int64_t>(column)) =
                    (value - normalization.mean[channel_index]) /
                    normalization.std[channel_index];
            }
        }
    }
    return output;
}

common::Result<std::vector<std::uint8_t>> logits_to_mask(
    const tensor::Tensor& logits, float threshold) {
    if (logits.rank() != 4 || logits.dim(0) != 1 || logits.dim(1) != 1) {
        return common::Status::error(common::StatusCode::ShapeMismatch,
                                     "logits must have shape [1, 1, H, W]");
    }
    if (logits.dim(2) <= 0 || logits.dim(3) <= 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "logits height and width must be positive");
    }
    if (!std::isfinite(threshold) || threshold < 0.0F || threshold > 1.0F) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "mask threshold must be in [0, 1]");
    }

    std::vector<std::uint8_t> mask(logits.numel());
    for (std::size_t index = 0; index < logits.numel(); ++index) {
        const float logit = logits[index];
        if (!std::isfinite(logit)) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "logits contain a non-finite value");
        }
        mask[index] = sigmoid(logit) >= threshold ? 255 : 0;
    }
    return mask;
}

common::Result<std::vector<std::uint8_t>> logits_to_binary_mask(
    const tensor::Tensor& logits, int foreground_class, float threshold) {
    if (logits.rank() != 4 || logits.dim(0) != 1 || logits.dim(1) != 2) {
        return common::Status::error(common::StatusCode::ShapeMismatch,
                                     "logits must have shape [1, 2, H, W]");
    }
    if (logits.dim(2) <= 0 || logits.dim(3) <= 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "logits height and width must be positive");
    }
    if (foreground_class != 0 && foreground_class != 1) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "foreground class must be 0 or 1");
    }
    if (!std::isfinite(threshold) || threshold < 0.0F || threshold > 1.0F) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "mask threshold must be in [0, 1]");
    }

    const int background_class = 1 - foreground_class;
    const std::size_t height = static_cast<std::size_t>(logits.dim(2));
    const std::size_t width = static_cast<std::size_t>(logits.dim(3));
    const std::size_t pixel_count = height * width;
    const float* foreground = logits.data_ptr() +
                              static_cast<std::size_t>(foreground_class) * pixel_count;
    const float* background = logits.data_ptr() +
                              static_cast<std::size_t>(background_class) * pixel_count;
    std::vector<std::uint8_t> mask(pixel_count);
    for (std::size_t index = 0; index < pixel_count; ++index) {
        const float foreground_logit = foreground[index];
        const float background_logit = background[index];
        if (!std::isfinite(foreground_logit) || !std::isfinite(background_logit)) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "logits contain a non-finite value");
        }
        mask[index] =
            sigmoid(foreground_logit - background_logit) >= threshold ? 255 : 0;
    }
    return mask;
}

common::Result<std::vector<std::uint8_t>> logits_to_class_mask(
    const tensor::Tensor& logits, int target_class, float threshold) {
    if (logits.rank() != 4 || logits.dim(0) != 1 || logits.dim(1) <= 0) {
        return common::Status::error(common::StatusCode::ShapeMismatch,
                                     "class logits must have shape [1, C, H, W]");
    }
    if (logits.dim(2) <= 0 || logits.dim(3) <= 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "logits height and width must be positive");
    }
    if (target_class < 0 || target_class >= logits.dim(1)) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "target class is outside the logits channel range");
    }
    if (!std::isfinite(threshold) || threshold < 0.0F || threshold > 1.0F) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "mask threshold must be in [0, 1]");
    }

    const std::size_t channels = static_cast<std::size_t>(logits.dim(1));
    const std::size_t height = static_cast<std::size_t>(logits.dim(2));
    const std::size_t width = static_cast<std::size_t>(logits.dim(3));
    const std::size_t pixel_count = height * width;
    const std::size_t target = static_cast<std::size_t>(target_class);
    const float* data = logits.data_ptr();
    std::vector<std::uint8_t> mask(pixel_count);
    for (std::size_t pixel = 0; pixel < pixel_count; ++pixel) {
        float maximum = data[pixel];
        if (!std::isfinite(maximum)) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "logits contain a non-finite value");
        }
        for (std::size_t channel = 1; channel < channels; ++channel) {
            const float value = data[channel * pixel_count + pixel];
            if (!std::isfinite(value)) {
                return common::Status::error(common::StatusCode::InvalidArgument,
                                             "logits contain a non-finite value");
            }
            if (value > maximum) {
                maximum = value;
            }
        }
        double sum = 0.0;
        for (std::size_t channel = 0; channel < channels; ++channel) {
            sum += std::exp(static_cast<double>(data[channel * pixel_count + pixel] -
                                                maximum));
        }
        const double target_probability =
            std::exp(static_cast<double>(data[target * pixel_count + pixel] - maximum)) /
            sum;
        mask[pixel] =
            static_cast<float>(target_probability) >= threshold ? 255 : 0;
    }
    return mask;
}

}
