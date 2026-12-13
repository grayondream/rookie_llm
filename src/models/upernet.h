#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "common/result.h"
#include "models/convnext.h"
#include "ops/conv2d.h"
#include "tensor/tensor.h"

namespace rookie::models {

struct UPerNetConvBlock {
    tensor::Tensor conv_weight;
    tensor::Tensor conv_bias;
    tensor::Tensor bn_weight;
    tensor::Tensor bn_bias;
    tensor::Tensor running_mean;
    tensor::Tensor running_var;
    ops::Conv2dParams conv_params;
    float bn_eps{1e-5F};

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct UPerNetPyramidPoolingBlock {
    std::int64_t pool_scale{1};
    UPerNetConvBlock conv;
};

struct UPerNetHead {
    UPerNetHead(std::int64_t hidden_size, std::int64_t num_classes,
                std::vector<std::int64_t> in_channels,
                std::vector<UPerNetPyramidPoolingBlock> psp_blocks,
                UPerNetConvBlock bottleneck,
                std::vector<UPerNetConvBlock> lateral_convs,
                std::vector<UPerNetConvBlock> fpn_convs,
                UPerNetConvBlock fpn_bottleneck,
                tensor::Tensor classifier_weight,
                tensor::Tensor classifier_bias);

    std::int64_t hidden_size;
    std::int64_t num_classes;
    std::vector<std::int64_t> in_channels;
    std::vector<UPerNetPyramidPoolingBlock> psp_blocks;
    UPerNetConvBlock bottleneck;
    std::vector<UPerNetConvBlock> lateral_convs;
    std::vector<UPerNetConvBlock> fpn_convs;
    UPerNetConvBlock fpn_bottleneck;
    tensor::Tensor classifier_weight;
    tensor::Tensor classifier_bias;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const std::array<tensor::Tensor, 4>& features) const;
};

struct UPerNet {
    UPerNet(ConvNextBackbone backbone, UPerNetHead head);

    ConvNextBackbone backbone;
    UPerNetHead head;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

}
