#pragma once

#include "common/result.h"
#include "models/resnet18_unet.h"
#include "ops/conv2d.h"
#include "ops/conv_transpose2d.h"
#include "ops/pooling.h"
#include "tensor/tensor.h"

namespace rookie::models {

struct DoubleConv {
    ConvNorm conv1;
    ConvNorm conv2;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct CarvanaDownBlock {
    ops::MaxPool2dParams pool_params;
    DoubleConv conv;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

struct CarvanaUpBlock {
    ops::ConvTranspose2dParams up_params;
    tensor::Tensor up_weight;
    tensor::Tensor up_bias;
    DoubleConv conv;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input, const tensor::Tensor& skip) const;
};

struct CarvanaUnet {
    DoubleConv inc;
    CarvanaDownBlock down1;
    CarvanaDownBlock down2;
    CarvanaDownBlock down3;
    CarvanaDownBlock down4;
    CarvanaUpBlock up1;
    CarvanaUpBlock up2;
    CarvanaUpBlock up3;
    CarvanaUpBlock up4;
    tensor::Tensor out_weight;
    tensor::Tensor out_bias;
    ops::Conv2dParams out_params;

    [[nodiscard]] common::Result<tensor::Tensor> forward(
        const tensor::Tensor& input) const;
};

}
