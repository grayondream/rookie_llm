#include "models/carvana_unet.h"

#include <string>
#include <utility>

#include "common/status.h"
#include "ops/concat.h"

namespace rookie::models {
namespace {

using common::Result;
using common::Status;
using common::StatusCode;
using tensor::Tensor;

}

common::Result<tensor::Tensor> DoubleConv::forward(const tensor::Tensor& input) const {
    auto first = conv1.forward(input);
    if (!first.ok()) {
        return first.status();
    }
    return conv2.forward(first.value());
}

common::Result<tensor::Tensor> CarvanaDownBlock::forward(const tensor::Tensor& input) const {
    auto pooled = ops::max_pool2d(input, pool_params);
    if (!pooled.ok()) {
        return pooled.status();
    }
    return conv.forward(pooled.value());
}

common::Result<tensor::Tensor> CarvanaUpBlock::forward(const tensor::Tensor& input,
                                                const tensor::Tensor& skip) const {
    auto upsampled = ops::conv_transpose2d(input, up_weight, up_bias, up_params);
    if (!upsampled.ok()) {
        return upsampled.status();
    }
    auto concatenated = ops::concat_channels(skip, upsampled.value());
    if (!concatenated.ok()) {
        return concatenated.status();
    }
    return conv.forward(concatenated.value());
}

common::Result<tensor::Tensor> CarvanaUnet::forward(
    const tensor::Tensor& input) const {
    if (input.rank() != 4) {
        return Status::error(StatusCode::ShapeMismatch,
                             "carvana_unet: input rank must be 4, got " +
                                 input.shape().to_string());
    }
    if (input.dim(1) != 3) {
        return Status::error(StatusCode::ShapeMismatch,
                             "carvana_unet: input channels must be 3, got " +
                                 std::to_string(input.dim(1)));
    }
    if (input.dim(2) <= 0 || input.dim(3) <= 0 || input.dim(2) % 16 != 0 ||
        input.dim(3) % 16 != 0) {
        return Status::error(StatusCode::ShapeMismatch,
                             "carvana_unet: input H/W must be positive multiples of 16, got " +
                                 input.shape().to_string());
    }

    auto x1 = inc.forward(input);
    if (!x1.ok()) {
        return x1.status();
    }
    auto x2 = down1.forward(x1.value());
    if (!x2.ok()) {
        return x2.status();
    }
    auto x3 = down2.forward(x2.value());
    if (!x3.ok()) {
        return x3.status();
    }
    auto x4 = down3.forward(x3.value());
    if (!x4.ok()) {
        return x4.status();
    }
    auto x5 = down4.forward(x4.value());
    if (!x5.ok()) {
        return x5.status();
    }

    auto up1 = this->up1.forward(x5.value(), x4.value());
    if (!up1.ok()) {
        return up1.status();
    }
    auto up2 = this->up2.forward(up1.value(), x3.value());
    if (!up2.ok()) {
        return up2.status();
    }
    auto up3 = this->up3.forward(up2.value(), x2.value());
    if (!up3.ok()) {
        return up3.status();
    }
    auto up4 = this->up4.forward(up3.value(), x1.value());
    if (!up4.ok()) {
        return up4.status();
    }
    return ops::conv2d(up4.value(), out_weight, out_bias, out_params);
}

}
