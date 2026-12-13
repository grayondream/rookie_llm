#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/status.h"
#include "ops/conv2d.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::Conv2dParams;
using rookie::ops::conv2d;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(Conv2dTest, ComputesSingleChannelValidConvolutionWithBias) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{1}, std::vector<float>{1.0F}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 13.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 17.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 25.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 29.0F);
}

TEST(Conv2dTest, AccumulatesAcrossInputChannels) {
    const Tensor input{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    const Tensor weight{Shape{1, 2, 1, 1}, std::vector<float>{2, 3}};
    const Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 17.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 22.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 27.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 32.0F);
}

TEST(Conv2dTest, SupportsStrideAndZeroPadding) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    const Conv2dParams params{.stride_h = 2, .stride_w = 2, .pad_h = 1, .pad_w = 1};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 5.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 11.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 28.0F);
}

TEST(Conv2dTest, AcceptsEmptyBias) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{0}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok());
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 12.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 28.0F);
}

TEST(Conv2dTest, ComputesSeparateGroups) {
    const Tensor input{Shape{1, 2, 1, 2}, std::vector<float>{1, 2, 3, 4}};
    const Tensor weight{Shape{2, 1, 1, 1}, std::vector<float>{2, 3}};
    const Tensor bias{Shape{2}, std::vector<float>{0.5F, -0.5F}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0,
                              .groups = 2};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 2, 1, 2}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 2.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 4.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 0), 8.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 1), 11.5F);
}

TEST(Conv2dTest, SupportsDepthwiseConvolution) {
    const Tensor input{Shape{1, 2, 2, 2},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    const Tensor weight{Shape{2, 1, 2, 2}, std::vector<float>{1, 1, 1, 1, 1, 1, 1, 1}};
    const Tensor bias{Shape{0}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1,
                              .groups = 2};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 2, 3, 3}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 10.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 1, 1), 26.0F);
}

TEST(Conv2dTest, RejectsGroupedInputChannelMismatch) {
    const Tensor input{Shape{1, 2, 2, 2}};
    const Tensor weight{Shape{2, 2, 1, 1}};
    const Tensor bias{Shape{2}};
    const Conv2dParams params{.groups = 2};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("channel"), std::string::npos);
}

TEST(Conv2dTest, RejectsNonPositiveGroups) {
    const Tensor input{Shape{1, 2, 2, 2}};
    const Tensor weight{Shape{2, 1, 1, 1}};
    const Tensor bias{Shape{2}};
    const Conv2dParams params{.groups = 0};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(result.status().message.find("groups"), std::string::npos);
}

TEST(Conv2dTest, RejectsNonFourDimensionalInput) {
    const Tensor input{Shape{1, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{1}};
    const Conv2dParams params;

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("conv2d"), std::string::npos);
    EXPECT_NE(result.status().message.find("rank"), std::string::npos);
}

TEST(Conv2dTest, RejectsInputChannelMismatch) {
    const Tensor input{Shape{1, 2, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{1}};
    const Conv2dParams params;

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("channel"), std::string::npos);
}

TEST(Conv2dTest, RejectsBiasShapeMismatch) {
    const Tensor input{Shape{1, 1, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{2}};
    const Conv2dParams params;

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("bias"), std::string::npos);
}

TEST(Conv2dTest, RejectsNonPositiveStride) {
    const Tensor input{Shape{1, 1, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{1}};
    const Conv2dParams params{.stride_h = 0, .stride_w = 1, .pad_h = 0, .pad_w = 0};

    const auto result = conv2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(result.status().message.find("stride"), std::string::npos);
}

TEST(Conv2dTest, InPlaceWritesExpectedValues) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{1}, std::vector<float>{1.0F}};
    Tensor out{Shape{1, 1, 2, 2}};
    const Conv2dParams params;

    const auto status = conv2d(input, weight, bias, out, params);

    EXPECT_TRUE(status.ok());
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 13.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 0, 1), 17.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 1, 0), 25.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 1, 1), 29.0F);
}

TEST(Conv2dTest, InPlaceRejectsWrongOutputShape) {
    const Tensor input{Shape{1, 1, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{1}};
    Tensor out{Shape{1, 1, 3, 3}};
    const Conv2dParams params;

    const auto status = conv2d(input, weight, bias, out, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
    EXPECT_NE(status.message.find("[1, 1, 2, 2]"), std::string::npos);
}

TEST(Conv2dTest, InPlaceRejectsAliasedOutput) {
    Tensor input{Shape{1, 1, 3, 3}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{1}};
    const Conv2dParams params;

    const auto status = conv2d(input, weight, bias, input, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

}
