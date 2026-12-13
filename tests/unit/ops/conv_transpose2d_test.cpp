#include <gtest/gtest.h>

#include <vector>

#include "common/status.h"
#include "ops/conv_transpose2d.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::ConvTranspose2dParams;
using rookie::ops::conv_transpose2d;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ConvTranspose2dTest, UpsamplesEachInputPixelWithKernelTwo) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{0}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto result = conv_transpose2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 4, 4}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 2), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 3), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 2), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 3), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 0), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 1), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 2), 4.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 3), 4.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 0), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 1), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 2), 4.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 3), 4.0F);
}

TEST(ConvTranspose2dTest, AddsBiasPerOutputChannel) {
    const Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{4.0F}};
    const Tensor weight{Shape{1, 2, 1, 1}, std::vector<float>{2.0F, 3.0F}};
    const Tensor bias{Shape{2}, std::vector<float>{1.0F, -1.0F}};
    const ConvTranspose2dParams params;

    const auto result = conv_transpose2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 2, 1, 1}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 9.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 0), 11.0F);
}

TEST(ConvTranspose2dTest, ComputesPaddedOutputShape) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const Tensor weight{Shape{1, 1, 3, 3}, std::vector<float>(9, 1.0F)};
    const Tensor bias{Shape{0}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2,
                                       .pad_h = 1, .pad_w = 1};

    const auto result = conv_transpose2d(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 3, 3}));
}

TEST(ConvTranspose2dTest, InPlaceWritesExpectedValues) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const Tensor weight{Shape{1, 1, 2, 2}, std::vector<float>{1, 1, 1, 1}};
    const Tensor bias{Shape{0}};
    Tensor out{Shape{1, 1, 4, 4}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto status = conv_transpose2d(input, weight, bias, out, params);

    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 3, 3), 4.0F);
}

TEST(ConvTranspose2dTest, RejectsNonFourDimensionalInput) {
    const Tensor input{Shape{1, 1, 2}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{0}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto result = conv_transpose2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("conv_transpose2d"), std::string::npos);
}

TEST(ConvTranspose2dTest, RejectsWrongBiasSize) {
    const Tensor input{Shape{1, 1, 2, 2}};
    const Tensor weight{Shape{1, 2, 2, 2}};
    const Tensor bias{Shape{1}, std::vector<float>{1.0F}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto result = conv_transpose2d(input, weight, bias, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ConvTranspose2dTest, InPlaceRejectsWrongOutputShape) {
    const Tensor input{Shape{1, 1, 2, 2}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{0}};
    Tensor out{Shape{1, 1, 3, 3}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto status = conv_transpose2d(input, weight, bias, out, params);

    ASSERT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
}

TEST(ConvTranspose2dTest, InPlaceRejectsAliasedOutput) {
    Tensor input{Shape{1, 1, 2, 2}};
    const Tensor weight{Shape{1, 1, 2, 2}};
    const Tensor bias{Shape{0}};
    const ConvTranspose2dParams params{.stride_h = 2, .stride_w = 2};

    const auto status = conv_transpose2d(input, weight, bias, input, params);

    ASSERT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

}
