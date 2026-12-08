#include "models/resnet18_unet.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "common/status.h"
#include "ops/activation.h"
#include "ops/batch_norm.h"
#include "ops/concat.h"
#include "ops/elementwise.h"

namespace rookie::models {
namespace {

using common::Result;
using common::Status;
using common::StatusCode;
using tensor::Tensor;

const Tensor& empty_bias() {
    static const Tensor bias{tensor::Shape{0}};
    return bias;
}

Result<Tensor> forward_layer(const std::vector<BasicBlock>& blocks, const Tensor& input) {
    if (blocks.empty()) {
        return Status::error(StatusCode::Internal, "resnet18: empty encoder layer");
    }
    auto first = blocks.front().forward(input);
    if (!first.ok()) {
        return first.status();
    }
    Tensor current = std::move(first.value());
    for (std::size_t index = 1; index < blocks.size(); ++index) {
        auto next = blocks[index].forward(current);
        if (!next.ok()) {
            return next.status();
        }
        current = std::move(next.value());
    }
    return current;
}

}

common::Result<tensor::Tensor> ConvNorm::forward(const tensor::Tensor& input) const {
    auto linear = forward_linear(input);
    if (!linear.ok()) {
        return linear.status();
    }
    return ops::relu(linear.value());
}

common::Result<tensor::Tensor> ConvNorm::forward_linear(
    const tensor::Tensor& input) const {
    auto conv = ops::conv2d(input, weight, empty_bias(), conv_params);
    if (!conv.ok()) {
        return conv.status();
    }
    return ops::batch_norm(conv.value(), bn_weight, bn_bias, running_mean, running_var,
                           ops::BatchNormParams{eps});
}

common::Result<tensor::Tensor> BasicBlock::forward(const tensor::Tensor& input) const {
    auto first = conv1.forward(input);
    if (!first.ok()) {
        return first.status();
    }
    auto second = conv2.forward_linear(first.value());
    if (!second.ok()) {
        return second.status();
    }

    if (downsample.has_value()) {
        auto identity = downsample->forward_linear(input);
        if (!identity.ok()) {
            return identity.status();
        }
        const auto status = ops::add_inplace(second.value(), identity.value());
        if (!status.ok()) {
            return status;
        }
    } else {
        const auto status = ops::add_inplace(second.value(), input);
        if (!status.ok()) {
            return status;
        }
    }
    return ops::relu(second.value());
}

common::Result<EncoderFeatures> Resnet18Encoder::forward(
    const tensor::Tensor& input) const {
    auto f0 = stem.forward(input);
    if (!f0.ok()) {
        return f0.status();
    }
    auto pooled = ops::max_pool2d(f0.value(), pool_params);
    if (!pooled.ok()) {
        return pooled.status();
    }
    auto f1 = forward_layer(layers[0], pooled.value());
    if (!f1.ok()) {
        return f1.status();
    }
    auto f2 = forward_layer(layers[1], f1.value());
    if (!f2.ok()) {
        return f2.status();
    }
    auto f3 = forward_layer(layers[2], f2.value());
    if (!f3.ok()) {
        return f3.status();
    }
    auto f4 = forward_layer(layers[3], f3.value());
    if (!f4.ok()) {
        return f4.status();
    }

    return EncoderFeatures{std::move(f0.value()), std::move(f1.value()),
                           std::move(f2.value()), std::move(f3.value()),
                           std::move(f4.value())};
}

common::Result<tensor::Tensor> DecoderBlock::forward(const tensor::Tensor& input,
                                                     const tensor::Tensor* skip) const {
    auto upsampled = ops::upsample(input, upsample_params);
    if (!upsampled.ok()) {
        return upsampled.status();
    }
    Tensor current = std::move(upsampled.value());
    if (skip != nullptr) {
        auto concatenated = ops::concat_channels(current, *skip);
        if (!concatenated.ok()) {
            return concatenated.status();
        }
        current = std::move(concatenated.value());
    }

    auto first = conv1.forward(current);
    if (!first.ok()) {
        return first.status();
    }
    return conv2.forward(first.value());
}

Resnet18Unet::Resnet18Unet(Resnet18Encoder encoder,
                           std::vector<DecoderBlock> decoder_blocks,
                           tensor::Tensor head_weight, tensor::Tensor head_bias,
                           ops::Conv2dParams head_params)
    : encoder_(std::move(encoder)),
      decoder_blocks_(std::move(decoder_blocks)),
      head_weight_(std::move(head_weight)),
      head_bias_(std::move(head_bias)),
      head_params_(head_params) {}

common::Result<tensor::Tensor> Resnet18Unet::forward(
    const tensor::Tensor& input) const {
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "resnet18_unet: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) != 3) {
        return Status::error(StatusCode::ShapeMismatch,
                             "resnet18_unet: input channels must be 3, got " +
                                 std::to_string(input.dim(1)));
    }
    if (input.dim(2) <= 0 || input.dim(3) <= 0 || input.dim(2) % 32 != 0 ||
        input.dim(3) % 32 != 0) {
        return Status::error(StatusCode::ShapeMismatch,
                             "resnet18_unet: input H/W must be positive multiples of 32, got " +
                                 input.shape().to_string());
    }
    if (decoder_blocks_.size() != 5) {
        return Status::error(StatusCode::Internal,
                             "resnet18_unet: decoder must have 5 blocks, got " +
                                 std::to_string(decoder_blocks_.size()));
    }

    auto features = encoder_.forward(input);
    if (!features.ok()) {
        return features.status();
    }
    EncoderFeatures& values = features.value();
    Tensor current = std::move(values.f4);
    const Tensor* skips[4] = {&values.f3, &values.f2, &values.f1, &values.f0};
    for (std::size_t index = 0; index < decoder_blocks_.size(); ++index) {
        const Tensor* skip = index < 4 ? skips[index] : nullptr;
        auto next = decoder_blocks_[index].forward(current, skip);
        if (!next.ok()) {
            return next.status();
        }
        current = std::move(next.value());
    }
    return ops::conv2d(current, head_weight_, head_bias_, head_params_);
}

}
