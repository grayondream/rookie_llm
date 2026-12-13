#include "models/convnext.h"

#include <cstddef>
#include <string>
#include <utility>

#include "common/status.h"
#include "ops/activation.h"
#include "ops/conv2d.h"
#include "ops/elementwise.h"
#include "ops/layer_norm.h"

namespace rookie::models {
namespace {

using common::Result;
using common::Status;
using common::StatusCode;
using tensor::Tensor;

const ops::Conv2dParams kPointwiseParams{.stride_h = 1, .stride_w = 1, .pad_h = 0,
                                         .pad_w = 0};

}

ConvNextBackbone::ConvNextBackbone(tensor::Tensor patch_weight,
                                   tensor::Tensor patch_bias,
                                   tensor::Tensor patch_norm_weight,
                                   tensor::Tensor patch_norm_bias,
                                   float patch_norm_eps)
    : patch_weight(std::move(patch_weight)),
      patch_bias(std::move(patch_bias)),
      patch_norm_weight(std::move(patch_norm_weight)),
      patch_norm_bias(std::move(patch_norm_bias)),
      patch_norm_eps(patch_norm_eps) {}

common::Result<tensor::Tensor> ConvNextLayer::forward(const tensor::Tensor& input) const {
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "convnext layer: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) != dw_weight.dim(0)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "convnext layer: input channels must match depthwise weight");
    }

    const std::int64_t channels = input.dim(1);
    auto depthwise = ops::conv2d(
        input, dw_weight, dw_bias,
        ops::Conv2dParams{.stride_h = 1, .stride_w = 1, .pad_h = 3, .pad_w = 3,
                          .groups = channels});
    if (!depthwise.ok()) {
        return depthwise.status();
    }
    auto normalized = ops::layer_norm(depthwise.value(), norm_weight, norm_bias,
                                     ops::LayerNormParams{.eps = norm_eps});
    if (!normalized.ok()) {
        return normalized.status();
    }
    auto pointwise1 = ops::conv2d(normalized.value(), pw1_weight, pw1_bias,
                                  kPointwiseParams);
    if (!pointwise1.ok()) {
        return pointwise1.status();
    }
    auto activated = ops::gelu(pointwise1.value());
    if (!activated.ok()) {
        return activated.status();
    }
    auto pointwise2 = ops::conv2d(activated.value(), pw2_weight, pw2_bias,
                                  kPointwiseParams);
    if (!pointwise2.ok()) {
        return pointwise2.status();
    }
    const Status residual = ops::add_inplace(pointwise2.value(), input);
    if (!residual.ok()) {
        return residual;
    }
    return std::move(pointwise2.value());
}

common::Result<tensor::Tensor> ConvNextStage::forward(
    const tensor::Tensor& input) const {
    if (layers.empty()) {
        return Status::error(StatusCode::Internal, "convnext stage: no layers");
    }

    auto initial = [&]() -> Result<Tensor> {
        const bool has_norm = downsample_norm_weight.has_value() ||
                              downsample_norm_bias.has_value();
        const bool has_conv = downsample_conv_weight.has_value() ||
                              downsample_conv_bias.has_value();
        if (!has_norm && !has_conv) {
            return input;
        }
        if (!downsample_norm_weight || !downsample_norm_bias ||
            !downsample_conv_weight || !downsample_conv_bias) {
            return Status::error(StatusCode::Internal,
                                 "convnext stage: incomplete downsampling weights");
        }
        auto normalized =
            ops::layer_norm(input, *downsample_norm_weight, *downsample_norm_bias,
                            ops::LayerNormParams{.eps = downsample_eps});
        if (!normalized.ok()) {
            return normalized.status();
        }
        return ops::conv2d(
            normalized.value(), *downsample_conv_weight, *downsample_conv_bias,
            ops::Conv2dParams{.stride_h = 2, .stride_w = 2, .pad_h = 0, .pad_w = 0});
    }();
    if (!initial.ok()) {
        return initial.status();
    }
    Tensor current = std::move(initial.value());

    for (const ConvNextLayer& layer : layers) {
        auto next = layer.forward(current);
        if (!next.ok()) {
            return next.status();
        }
        current = std::move(next.value());
    }
    return current;
}

common::Result<std::array<tensor::Tensor, 4>> ConvNextBackbone::forward(
    const tensor::Tensor& input) const {
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "convnext backbone: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) != 3) {
        return Status::error(StatusCode::ShapeMismatch,
                             "convnext backbone: input channels must be 3");
    }
    if (input.dim(2) <= 0 || input.dim(3) <= 0 || input.dim(2) % 32 != 0 ||
        input.dim(3) % 32 != 0) {
        return Status::error(StatusCode::ShapeMismatch,
                             "convnext backbone: input H/W must be positive multiples of 32");
    }
    if (stages.size() != 4 || output_norm_weight.size() != 4 ||
        output_norm_bias.size() != 4 || output_norm_eps.size() != 4) {
        return Status::error(StatusCode::Internal,
                             "convnext backbone: expected four stages and four output norms");
    }

    auto patch = ops::conv2d(
        input, patch_weight, patch_bias,
        ops::Conv2dParams{.stride_h = 4, .stride_w = 4, .pad_h = 0, .pad_w = 0});
    if (!patch.ok()) {
        return patch.status();
    }
    auto stem = ops::layer_norm(patch.value(), patch_norm_weight, patch_norm_bias,
                               ops::LayerNormParams{.eps = patch_norm_eps});
    if (!stem.ok()) {
        return stem.status();
    }

    std::array<std::optional<Tensor>, 4> features;
    Tensor current = std::move(stem.value());
    for (std::size_t index = 0; index < stages.size(); ++index) {
        auto next = stages[index].forward(current);
        if (!next.ok()) {
            return next.status();
        }
        auto normalized = ops::layer_norm(
            next.value(), output_norm_weight[index], output_norm_bias[index],
            ops::LayerNormParams{.eps = output_norm_eps[index]});
        if (!normalized.ok()) {
            return normalized.status();
        }
        features[index] = std::move(normalized.value());
        current = std::move(next.value());
    }
    return std::array<Tensor, 4>{std::move(*features[0]), std::move(*features[1]),
                                 std::move(*features[2]), std::move(*features[3])};
}

}
