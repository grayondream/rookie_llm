#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "common/result.h"
#include "tensor/tensor.h"

namespace rookie::io {

inline constexpr int kRgbChannels = 3;

struct ImageNormalization {
    std::array<float, kRgbChannels> mean{0.0F, 0.0F, 0.0F};
    std::array<float, kRgbChannels> std{1.0F, 1.0F, 1.0F};
};

[[nodiscard]] common::Result<tensor::Tensor> rgb8_to_tensor(
    std::span<const std::uint8_t> rgb, int height, int width,
    ImageNormalization normalization = {});

[[nodiscard]] common::Result<std::vector<std::uint8_t>> logits_to_mask(
    const tensor::Tensor& logits, float threshold = 0.5F);

[[nodiscard]] common::Result<std::vector<std::uint8_t>> logits_to_binary_mask(
    const tensor::Tensor& logits, int foreground_class = 1, float threshold = 0.5F);

[[nodiscard]] common::Result<std::vector<std::uint8_t>> logits_to_class_mask(
    const tensor::Tensor& logits, int target_class, float threshold = 0.5F);

}
