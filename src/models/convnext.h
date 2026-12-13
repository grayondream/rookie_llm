#pragma once

#include <array>
#include <optional>
#include <vector>

#include "common/result.h"
#include "tensor/tensor.h"

namespace rookie::models {

struct ConvNextLayer {
    tensor::Tensor dw_weight;
    tensor::Tensor dw_bias;
    tensor::Tensor norm_weight;
    tensor::Tensor norm_bias;
    tensor::Tensor pw1_weight;
    tensor::Tensor pw1_bias;
    tensor::Tensor pw2_weight;
    tensor::Tensor pw2_bias;
    float norm_eps{1e-6F};

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct ConvNextStage {
    std::optional<tensor::Tensor> downsample_norm_weight;
    std::optional<tensor::Tensor> downsample_norm_bias;
    std::optional<tensor::Tensor> downsample_conv_weight;
    std::optional<tensor::Tensor> downsample_conv_bias;
    float downsample_eps{1e-6F};
    std::vector<ConvNextLayer> layers;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct ConvNextBackbone {
    ConvNextBackbone(tensor::Tensor patch_weight, tensor::Tensor patch_bias,
                     tensor::Tensor patch_norm_weight, tensor::Tensor patch_norm_bias,
                     float patch_norm_eps = 1e-6F);

    tensor::Tensor patch_weight;
    tensor::Tensor patch_bias;
    tensor::Tensor patch_norm_weight;
    tensor::Tensor patch_norm_bias;
    float patch_norm_eps{1e-6F};
    std::vector<ConvNextStage> stages;
    std::vector<tensor::Tensor> output_norm_weight;
    std::vector<tensor::Tensor> output_norm_bias;
    std::vector<float> output_norm_eps;

    [[nodiscard]] common::Result<std::array<tensor::Tensor, 4>> forward(
        const tensor::Tensor& input) const;
};

}
