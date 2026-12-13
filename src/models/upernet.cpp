#include "models/upernet.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "common/status.h"
#include "ops/adaptive_avg_pool.h"
#include "ops/batch_norm.h"
#include "ops/concat.h"
#include "ops/elementwise.h"
#include "ops/resize.h"
#include "ops/activation.h"

namespace rookie::models {
namespace {

using common::Result;
using common::Status;
using common::StatusCode;
using tensor::Tensor;

const ops::Conv2dParams kClassifierParams{.stride_h = 1, .stride_w = 1, .pad_h = 0,
                                          .pad_w = 0};

}

common::Result<tensor::Tensor> UPerNetConvBlock::forward(
    const tensor::Tensor& input) const {
    auto convolution = ops::conv2d(input, conv_weight, conv_bias, conv_params);
    if (!convolution.ok()) {
        return convolution.status();
    }
    auto normalized = ops::batch_norm(convolution.value(), bn_weight, bn_bias,
                                      running_mean, running_var,
                                      ops::BatchNormParams{.eps = bn_eps});
    if (!normalized.ok()) {
        return normalized.status();
    }
    return ops::relu(normalized.value());
}

UPerNetHead::UPerNetHead(std::int64_t hidden_size, std::int64_t num_classes,
                         std::vector<std::int64_t> in_channels,
                         std::vector<UPerNetPyramidPoolingBlock> psp_blocks,
                         UPerNetConvBlock bottleneck,
                         std::vector<UPerNetConvBlock> lateral_convs,
                         std::vector<UPerNetConvBlock> fpn_convs,
                         UPerNetConvBlock fpn_bottleneck,
                         tensor::Tensor classifier_weight,
                         tensor::Tensor classifier_bias)
    : hidden_size(hidden_size),
      num_classes(num_classes),
      in_channels(std::move(in_channels)),
      psp_blocks(std::move(psp_blocks)),
      bottleneck(std::move(bottleneck)),
      lateral_convs(std::move(lateral_convs)),
      fpn_convs(std::move(fpn_convs)),
      fpn_bottleneck(std::move(fpn_bottleneck)),
      classifier_weight(std::move(classifier_weight)),
      classifier_bias(std::move(classifier_bias)) {}

common::Result<tensor::Tensor> UPerNetHead::forward(
    const std::array<tensor::Tensor, 4>& features) const {
    if (in_channels.size() != 4 || psp_blocks.size() != 4 ||
        lateral_convs.size() != 3 || fpn_convs.size() != 3) {
        return Status::error(StatusCode::Internal,
                             "upernet head: invalid number of feature levels or blocks");
    }

    std::vector<Tensor> laterals;
    laterals.reserve(4);
    for (std::size_t index = 0; index < 3; ++index) {
        auto lateral = lateral_convs[index].forward(features[index]);
        if (!lateral.ok()) {
            return lateral.status();
        }
        laterals.push_back(std::move(lateral.value()));
    }

    const Tensor& top = features[3];
    std::vector<Tensor> psp_outputs;
    psp_outputs.reserve(psp_blocks.size());
    for (const UPerNetPyramidPoolingBlock& block : psp_blocks) {
        auto pooled = ops::adaptive_avg_pool2d(
            top, ops::AdaptiveAvgPool2dParams{.out_h = block.pool_scale,
                                              .out_w = block.pool_scale});
        if (!pooled.ok()) {
            return pooled.status();
        }
        auto convolved = block.conv.forward(pooled.value());
        if (!convolved.ok()) {
            return convolved.status();
        }
        auto resized = ops::resize_bilinear(
            convolved.value(),
            ops::ResizeBilinearParams{.out_h = top.dim(2), .out_w = top.dim(3)});
        if (!resized.ok()) {
            return resized.status();
        }
        psp_outputs.push_back(std::move(resized.value()));
    }

    std::vector<const Tensor*> psp_inputs;
    psp_inputs.reserve(1 + psp_outputs.size());
    psp_inputs.push_back(&top);
    for (const Tensor& output : psp_outputs) {
        psp_inputs.push_back(&output);
    }
    auto psp_concat = ops::concat_channels(psp_inputs);
    if (!psp_concat.ok()) {
        return psp_concat.status();
    }
    auto psp_bottleneck = bottleneck.forward(psp_concat.value());
    if (!psp_bottleneck.ok()) {
        return psp_bottleneck.status();
    }
    laterals.push_back(std::move(psp_bottleneck.value()));

    for (std::size_t index = 3; index > 0; --index) {
        auto resized = ops::resize_bilinear(
            laterals[index],
            ops::ResizeBilinearParams{.out_h = laterals[index - 1].dim(2),
                                      .out_w = laterals[index - 1].dim(3)});
        if (!resized.ok()) {
            return resized.status();
        }
        const Status added = ops::add_inplace(laterals[index - 1], resized.value());
        if (!added.ok()) {
            return added;
        }
    }

    std::vector<Tensor> fpn_outputs;
    fpn_outputs.reserve(4);
    for (std::size_t index = 0; index < 3; ++index) {
        auto convolved = fpn_convs[index].forward(laterals[index]);
        if (!convolved.ok()) {
            return convolved.status();
        }
        fpn_outputs.push_back(std::move(convolved.value()));
    }
    fpn_outputs.push_back(std::move(laterals[3]));

    for (std::size_t index = 3; index > 0; --index) {
        auto resized = ops::resize_bilinear(
            fpn_outputs[index],
            ops::ResizeBilinearParams{.out_h = fpn_outputs[0].dim(2),
                                      .out_w = fpn_outputs[0].dim(3)});
        if (!resized.ok()) {
            return resized.status();
        }
        fpn_outputs[index] = std::move(resized.value());
    }

    std::vector<const Tensor*> fpn_inputs;
    fpn_inputs.reserve(fpn_outputs.size());
    for (const Tensor& output : fpn_outputs) {
        fpn_inputs.push_back(&output);
    }
    auto fpn_concat = ops::concat_channels(fpn_inputs);
    if (!fpn_concat.ok()) {
        return fpn_concat.status();
    }
    auto fpn_bottleneck_output = fpn_bottleneck.forward(fpn_concat.value());
    if (!fpn_bottleneck_output.ok()) {
        return fpn_bottleneck_output.status();
    }
    return ops::conv2d(fpn_bottleneck_output.value(), classifier_weight,
                       classifier_bias, kClassifierParams);
}

UPerNet::UPerNet(ConvNextBackbone backbone, UPerNetHead head)
    : backbone(std::move(backbone)), head(std::move(head)) {}

common::Result<tensor::Tensor> UPerNet::forward(
    const tensor::Tensor& input) const {
    auto features = backbone.forward(input);
    if (!features.ok()) {
        return features.status();
    }
    auto logits = head.forward(features.value());
    if (!logits.ok()) {
        return logits.status();
    }
    return ops::resize_bilinear(
        logits.value(),
        ops::ResizeBilinearParams{.out_h = input.dim(2), .out_w = input.dim(3)});
}

}
