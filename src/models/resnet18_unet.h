#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "common/result.h"
#include "ops/conv2d.h"
#include "ops/pooling.h"
#include "ops/upsample.h"
#include "tensor/tensor.h"

namespace rookie::models {

struct ConvNorm {
    tensor::Tensor weight;
    tensor::Tensor bn_weight;
    tensor::Tensor bn_bias;
    tensor::Tensor running_mean;
    tensor::Tensor running_var;
    ops::Conv2dParams conv_params;
    float eps{1e-5F};

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
    [[nodiscard]] common::Result<tensor::Tensor> forward_linear(
        const tensor::Tensor& input) const;
};

struct BasicBlock {
    ConvNorm conv1;
    ConvNorm conv2;
    std::optional<ConvNorm> downsample;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct EncoderFeatures {
    tensor::Tensor f0;
    tensor::Tensor f1;
    tensor::Tensor f2;
    tensor::Tensor f3;
    tensor::Tensor f4;
};

struct Resnet18Encoder {
    ConvNorm stem;
    ops::MaxPool2dParams pool_params;
    std::array<std::vector<BasicBlock>, 4> layers;

    [[nodiscard]] common::Result<EncoderFeatures> forward(
        const tensor::Tensor& input) const;
};

struct DecoderBlock {
    ConvNorm conv1;
    ConvNorm conv2;
    ops::UpsampleParams upsample_params;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input, const tensor::Tensor* skip) const;
};

class Resnet18Unet {
public:
    Resnet18Unet(Resnet18Encoder encoder, std::vector<DecoderBlock> decoder_blocks,
                 tensor::Tensor head_weight, tensor::Tensor head_bias,
                 ops::Conv2dParams head_params);

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;

private:
    Resnet18Encoder encoder_;
    std::vector<DecoderBlock> decoder_blocks_;
    tensor::Tensor head_weight_;
    tensor::Tensor head_bias_;
    ops::Conv2dParams head_params_;
};

}
