#pragma once

#include <cstdint>

#include "common/result.h"
#include "ops/conv2d.h"
#include "ops/pooling.h"
#include "ops/upsample.h"
#include "tensor/tensor.h"

namespace rookie::models {

struct ConvBlock {
    tensor::Tensor weight;
    tensor::Tensor bias;
    ops::Conv2dParams params;

    [[nodiscard]] common::Result<tensor::Tensor> forward(const tensor::Tensor& input) const;
};

struct DownBlockOutput {
    tensor::Tensor skip;
    tensor::Tensor pooled;
};

struct DownBlock {
    ConvBlock conv;
    ops::MaxPool2dParams pool_params;

    [[nodiscard]] common::Result<DownBlockOutput> forward(const tensor::Tensor& input) const;
};

struct UpBlock {
    ConvBlock conv;
    ops::UpsampleParams upsample_params;

    [[nodiscard]] common::Result<tensor::Tensor> forward(const tensor::Tensor& input,
                                                         const tensor::Tensor& skip) const;
};

struct MiniUnetConfig {
    std::int64_t in_channels{1};
    std::int64_t base_channels{8};
    std::int64_t out_channels{1};
};

class MiniUnet {
public:
    static common::Result<MiniUnet> create(const MiniUnetConfig& config);

    [[nodiscard]] common::Result<tensor::Tensor> forward(const tensor::Tensor& input) const;

private:
    MiniUnet(DownBlock down1, DownBlock down2, ConvBlock bottleneck, UpBlock up1, UpBlock up2,
             ConvBlock output);

    DownBlock down1_;
    DownBlock down2_;
    ConvBlock bottleneck_;
    UpBlock up1_;
    UpBlock up2_;
    ConvBlock output_;
};

}
