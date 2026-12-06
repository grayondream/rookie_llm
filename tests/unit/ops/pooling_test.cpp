#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/status.h"
#include "ops/pooling.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::MaxPool2dParams;
using rookie::ops::max_pool2d;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(MaxPool2dTest, ComputesNonOverlappingMaxPoolWithDefaults) {
    const Tensor input{Shape{1, 1, 4, 4},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}};
    const MaxPool2dParams params;

    const auto result = max_pool2d(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 6.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 8.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 14.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 16.0F);
}

TEST(MaxPool2dTest, SupportsPaddingAndStrideOne) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const MaxPool2dParams params{
        .kernel_h = 2, .kernel_w = 2, .stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};

    const auto result = max_pool2d(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 4, 4};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 5.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 2), 9.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 3), 9.0F);
}

TEST(MaxPool2dTest, PoolsEachChannelIndependently) {
    const Tensor input{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    const MaxPool2dParams params;

    const auto result = max_pool2d(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 2, 1, 1};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 4.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 0), 8.0F);
}

TEST(MaxPool2dTest, RejectsNonFourDimensionalInput) {
    const Tensor input{Shape{1, 4, 4}};
    const MaxPool2dParams params;

    const auto result = max_pool2d(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("max_pool2d"), std::string::npos);
    EXPECT_NE(result.status().message.find("rank"), std::string::npos);
}

TEST(MaxPool2dTest, RejectsNonPositiveKernel) {
    const Tensor input{Shape{1, 1, 4, 4}};
    const MaxPool2dParams params{.kernel_h = 0, .kernel_w = 2, .stride_h = 2, .stride_w = 2};

    const auto result = max_pool2d(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(result.status().message.find("kernel"), std::string::npos);
}

TEST(MaxPool2dTest, RejectsPaddingLargerThanHalfKernel) {
    const Tensor input{Shape{1, 1, 4, 4}};
    const MaxPool2dParams params{
        .kernel_h = 2, .kernel_w = 2, .stride_h = 2, .stride_w = 2, .pad_h = 2, .pad_w = 0};

    const auto result = max_pool2d(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(result.status().message.find("padding"), std::string::npos);
}

TEST(MaxPool2dTest, InPlaceWritesExpectedValues) {
    const Tensor input{Shape{1, 1, 4, 4},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}};
    Tensor out{Shape{1, 1, 2, 2}};
    const MaxPool2dParams params;

    const auto status = max_pool2d(input, out, params);

    EXPECT_TRUE(status.ok());
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 6.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 0, 1), 8.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 1, 0), 14.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 1, 1), 16.0F);
}

TEST(MaxPool2dTest, InPlaceRejectsWrongOutputShape) {
    const Tensor input{Shape{1, 1, 4, 4}};
    Tensor out{Shape{1, 1, 4, 4}};
    const MaxPool2dParams params;

    const auto status = max_pool2d(input, out, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
    EXPECT_NE(status.message.find("[1, 1, 2, 2]"), std::string::npos);
}

TEST(MaxPool2dTest, InPlaceRejectsAliasedOutput) {
    Tensor input{Shape{1, 1, 4, 4}};
    const MaxPool2dParams params;

    const auto status = max_pool2d(input, input, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

}
