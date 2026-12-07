#include "models/unet.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "ops/activation.h"

namespace rookie::models {
namespace {

ConvBlock make_conv_block(std::int64_t in_channels, std::int64_t out_channels,
                          std::int64_t kernel, std::int64_t padding) {
    tensor::Tensor weight{tensor::Shape{out_channels, in_channels, kernel, kernel}};
    const float fan_in = static_cast<float>(in_channels * kernel * kernel);
    weight.fill(1.0F / fan_in);

    tensor::Tensor bias{tensor::Shape{out_channels}};
    bias.fill(0.0F);

    ops::Conv2dParams params;
    params.pad_h = padding;
    params.pad_w = padding;
    return ConvBlock{std::move(weight), std::move(bias), params};
}

tensor::Tensor concat_channels(const tensor::Tensor& first, const tensor::Tensor& second) {
    const std::size_t batch = static_cast<std::size_t>(first.dim(0));
    const std::size_t first_channels = static_cast<std::size_t>(first.dim(1));
    const std::size_t second_channels = static_cast<std::size_t>(second.dim(1));
    const std::size_t plane =
        static_cast<std::size_t>(first.dim(2)) * static_cast<std::size_t>(first.dim(3));
    const std::size_t out_channels = first_channels + second_channels;

    tensor::Tensor out{tensor::Shape{first.dim(0), first.dim(1) + second.dim(1), first.dim(2),
                                     first.dim(3)}};
    for (std::size_t index = 0; index < batch; ++index) {
        float* out_data = out.data_ptr() + index * out_channels * plane;
        std::copy_n(first.data_ptr() + index * first_channels * plane, first_channels * plane,
                    out_data);
        std::copy_n(second.data_ptr() + index * second_channels * plane, second_channels * plane,
                    out_data + first_channels * plane);
    }
    return out;
}

}

common::Result<tensor::Tensor> ConvBlock::forward(const tensor::Tensor& input) const {
    const auto conv = ops::conv2d(input, weight, bias, params);
    if (!conv.ok()) {
        return conv.status();
    }
    return ops::relu(conv.value());
}

common::Result<DownBlockOutput> DownBlock::forward(const tensor::Tensor& input) const {
    auto conv_result = conv.forward(input);
    if (!conv_result.ok()) {
        return conv_result.status();
    }

    tensor::Tensor skip = std::move(conv_result.value());
    auto pooled = ops::max_pool2d(skip, pool_params);
    if (!pooled.ok()) {
        return pooled.status();
    }
    return DownBlockOutput{std::move(skip), std::move(pooled.value())};
}

common::Result<tensor::Tensor> UpBlock::forward(const tensor::Tensor& input,
                                                const tensor::Tensor& skip) const {
    auto upsampled = ops::upsample(input, upsample_params);
    if (!upsampled.ok()) {
        return upsampled.status();
    }
    if (skip.rank() != 4) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "up_block: skip rank must be 4, got " + skip.shape().to_string());
    }
    if (conv.weight.rank() != 4) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "up_block: conv weight rank must be 4, got " + conv.weight.shape().to_string());
    }

    const tensor::Tensor& up = upsampled.value();
    if (skip.dim(0) != up.dim(0) || skip.dim(2) != up.dim(2) || skip.dim(3) != up.dim(3)) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "up_block: skip shape " + skip.shape().to_string() +
                " must match upsampled shape " + up.shape().to_string());
    }
    const std::int64_t expected_skip_channels = conv.weight.dim(1) - up.dim(1);
    if (expected_skip_channels < 0 || skip.dim(1) != expected_skip_channels) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "up_block: skip channels must be " + std::to_string(expected_skip_channels) +
                ", got " + std::to_string(skip.dim(1)));
    }

    const tensor::Tensor concatenated = concat_channels(up, skip);
    return conv.forward(concatenated);
}

MiniUnet::MiniUnet(DownBlock down1, DownBlock down2, ConvBlock bottleneck, UpBlock up1,
                   UpBlock up2, ConvBlock output)
    : down1_(std::move(down1)),
      down2_(std::move(down2)),
      bottleneck_(std::move(bottleneck)),
      up1_(std::move(up1)),
      up2_(std::move(up2)),
      output_(std::move(output)) {}

common::Result<MiniUnet> MiniUnet::create(const MiniUnetConfig& config) {
    if (config.in_channels <= 0) {
        return common::Status::error(
            common::StatusCode::InvalidArgument,
            "mini_unet: in_channels must be positive, got " +
                std::to_string(config.in_channels));
    }
    if (config.base_channels <= 0) {
        return common::Status::error(
            common::StatusCode::InvalidArgument,
            "mini_unet: base_channels must be positive, got " +
                std::to_string(config.base_channels));
    }
    if (config.out_channels <= 0) {
        return common::Status::error(
            common::StatusCode::InvalidArgument,
            "mini_unet: out_channels must be positive, got " +
                std::to_string(config.out_channels));
    }

    const std::int64_t channels1 = config.base_channels;
    const std::int64_t channels2 = channels1 * 2;
    const std::int64_t channels3 = channels1 * 4;
    return MiniUnet{
        DownBlock{make_conv_block(config.in_channels, channels1, 3, 1),
                  ops::MaxPool2dParams{}},
        DownBlock{make_conv_block(channels1, channels2, 3, 1), ops::MaxPool2dParams{}},
        make_conv_block(channels2, channels3, 3, 1),
        UpBlock{make_conv_block(channels3 + channels2, channels2, 3, 1),
                ops::UpsampleParams{}},
        UpBlock{make_conv_block(channels2 + channels1, channels1, 3, 1),
                ops::UpsampleParams{}},
        make_conv_block(channels1, config.out_channels, 1, 0)};
}

common::Result<tensor::Tensor> MiniUnet::forward(const tensor::Tensor& input) const {
    if (input.rank() != 4) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "mini_unet: input rank must be 4, got " + input.shape().to_string());
    }
    if (input.dim(2) <= 0 || input.dim(3) <= 0) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "mini_unet: input must have positive H/W, got " + input.shape().to_string());
    }
    if (input.dim(2) % 4 != 0 || input.dim(3) % 4 != 0) {
        return common::Status::error(
            common::StatusCode::ShapeMismatch,
            "mini_unet: input H/W must be divisible by 4, got " +
                input.shape().to_string());
    }

    const auto down1 = down1_.forward(input);
    if (!down1.ok()) {
        return down1.status();
    }
    const auto down2 = down2_.forward(down1.value().pooled);
    if (!down2.ok()) {
        return down2.status();
    }
    const auto bottleneck = bottleneck_.forward(down2.value().pooled);
    if (!bottleneck.ok()) {
        return bottleneck.status();
    }
    const auto up1 = up1_.forward(bottleneck.value(), down2.value().skip);
    if (!up1.ok()) {
        return up1.status();
    }
    const auto up2 = up2_.forward(up1.value(), down1.value().skip);
    if (!up2.ok()) {
        return up2.status();
    }
    return output_.forward(up2.value());
}

}
