#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "models/unet.h"
#include "ops/conv2d.h"
#include "ops/pooling.h"
#include "ops/upsample.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::models::ConvBlock;
using rookie::models::DownBlock;
using rookie::models::MiniUnet;
using rookie::models::MiniUnetConfig;
using rookie::models::UpBlock;
using rookie::ops::Conv2dParams;
using rookie::ops::MaxPool2dParams;
using rookie::ops::UpsampleParams;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ConvBlockTest, AppliesConvolutionThenRelu) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const Tensor weight{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    const Tensor bias{Shape{1}, std::vector<float>{-2.0F}};
    const Conv2dParams params;
    const ConvBlock block{weight, bias, params};

    const auto result = block.forward(input);

    ASSERT_TRUE(result.ok());
    const Shape expected{1, 1, 2, 2};
    EXPECT_EQ(result.value().shape(), expected);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 2.0F);
}

TEST(DownBlockTest, ReturnsPooledOutputAndSkip) {
    const Tensor input{Shape{1, 1, 4, 4},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}};
    const Tensor weight{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    const Tensor bias{Shape{1}, std::vector<float>{1.0F}};
    const Conv2dParams conv_params;
    const MaxPool2dParams pool_params;
    const DownBlock block{ConvBlock{weight, bias, conv_params}, pool_params};

    const auto result = block.forward(input);

    ASSERT_TRUE(result.ok());
    const Shape skip_shape{1, 1, 4, 4};
    EXPECT_EQ(result.value().skip.shape(), skip_shape);
    EXPECT_FLOAT_EQ(result.value().skip(0, 0, 0, 0), 2.0F);
    EXPECT_FLOAT_EQ(result.value().skip(0, 0, 3, 3), 17.0F);
    const Shape pooled_shape{1, 1, 2, 2};
    EXPECT_EQ(result.value().pooled.shape(), pooled_shape);
    EXPECT_FLOAT_EQ(result.value().pooled(0, 0, 0, 0), 7.0F);
    EXPECT_FLOAT_EQ(result.value().pooled(0, 0, 0, 1), 9.0F);
    EXPECT_FLOAT_EQ(result.value().pooled(0, 0, 1, 0), 15.0F);
    EXPECT_FLOAT_EQ(result.value().pooled(0, 0, 1, 1), 17.0F);
}

TEST(UpBlockTest, UpsamplesConcatsAndConvolves) {
    const Tensor input{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    const Tensor skip{Shape{1, 1, 4, 4},
                      std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}};
    const Tensor weight{Shape{1, 3, 1, 1}, std::vector<float>{1.0F, 10.0F, 100.0F}};
    const Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    const Conv2dParams conv_params;
    const UpsampleParams upsample_params;
    const UpBlock block{ConvBlock{weight, bias, conv_params}, upsample_params};

    const auto result = block.forward(input, skip);

    ASSERT_TRUE(result.ok());
    const Shape expected{1, 1, 4, 4};
    EXPECT_EQ(result.value().shape(), expected);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 151.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 3), 462.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 0), 1373.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 3), 1684.0F);
}

TEST(UpBlockTest, RejectsSkipChannelMismatch) {
    const Tensor input{Shape{1, 2, 2, 2}};
    const Tensor skip{Shape{1, 2, 4, 4}};
    const Tensor weight{Shape{1, 3, 1, 1}};
    const Tensor bias{Shape{1}};
    const Conv2dParams conv_params;
    const UpsampleParams upsample_params;
    const UpBlock block{ConvBlock{weight, bias, conv_params}, upsample_params};

    const auto result = block.forward(input, skip);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("skip"), std::string::npos);
}

TEST(MiniUnetTest, ForwardProducesExpectedShape) {
    const auto model = MiniUnet::create(
        MiniUnetConfig{.in_channels = 1, .base_channels = 2, .out_channels = 3});
    ASSERT_TRUE(model.ok());
    Tensor input{Shape{1, 1, 16, 16}};
    input.fill(1.0F);

    const auto result = model.value().forward(input);

    ASSERT_TRUE(result.ok());
    const Shape expected{1, 3, 16, 16};
    EXPECT_EQ(result.value().shape(), expected);
}

TEST(MiniUnetTest, ForwardIsDeterministic) {
    const auto model = MiniUnet::create(
        MiniUnetConfig{.in_channels = 1, .base_channels = 2, .out_channels = 1});
    ASSERT_TRUE(model.ok());
    Tensor input{Shape{1, 1, 16, 16}};
    for (std::size_t index = 0; index < input.numel(); ++index) {
        input[index] = static_cast<float>(index);
    }

    const auto first = model.value().forward(input);
    const auto second = model.value().forward(input);

    ASSERT_TRUE(first.ok());
    ASSERT_TRUE(second.ok());
    EXPECT_EQ(first.value().shape(), second.value().shape());
    for (std::size_t index = 0; index < first.value().numel(); ++index) {
        EXPECT_FLOAT_EQ(first.value()[index], second.value()[index]);
    }
}

TEST(MiniUnetTest, RejectsNonPositiveChannels) {
    const auto model = MiniUnet::create(
        MiniUnetConfig{.in_channels = 0, .base_channels = 2, .out_channels = 1});

    ASSERT_FALSE(model.ok());
    EXPECT_EQ(model.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(model.status().message.find("in_channels"), std::string::npos);
}

TEST(MiniUnetTest, RejectsInputNotDivisibleByFour) {
    const auto model = MiniUnet::create(
        MiniUnetConfig{.in_channels = 1, .base_channels = 2, .out_channels = 1});
    ASSERT_TRUE(model.ok());
    Tensor input{Shape{1, 1, 15, 15}};

    const auto result = model.value().forward(input);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("divisible"), std::string::npos);
}

}
