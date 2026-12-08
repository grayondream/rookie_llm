#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "models/resnet18_unet.h"

namespace {

using rookie::models::BasicBlock;
using rookie::models::ConvNorm;
using rookie::ops::Conv2dParams;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

ConvNorm make_identity_bn_conv(float weight_value) {
    return ConvNorm{
        Tensor{Shape{1, 1, 1, 1}, std::vector<float>{weight_value}},
        Tensor{Shape{1}, std::vector<float>{1.0F}},
        Tensor{Shape{1}, std::vector<float>{0.0F}},
        Tensor{Shape{1}, std::vector<float>{0.0F}},
        Tensor{Shape{1}, std::vector<float>{1.0F}},
        Conv2dParams{},
        0.0F,
    };
}

TEST(Resnet18UnetTest, BasicBlockAppliesReluAfterResidualAdd) {
    BasicBlock block{make_identity_bn_conv(1.0F), make_identity_bn_conv(-1.0F),
                     std::nullopt};
    Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F}};

    const auto result = block.forward(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    for (std::size_t index = 0; index < result.value().numel(); ++index) {
        EXPECT_FLOAT_EQ(result.value()[index], 0.0F);
    }
}

TEST(Resnet18UnetTest, BasicBlockUsesLinearDownsample) {
    BasicBlock block{make_identity_bn_conv(-1.0F), make_identity_bn_conv(1.0F),
                     make_identity_bn_conv(1.0F)};
    Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{-1.0F}};

    const auto result = block.forward(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_FLOAT_EQ(result.value()[0], 0.0F);
}

}
