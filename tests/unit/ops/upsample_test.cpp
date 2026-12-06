#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/status.h"
#include "ops/upsample.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::UpsampleParams;
using rookie::ops::upsample;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(UpsampleTest, RepeatsEachPixelWithScaleTwo) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const UpsampleParams params;

    const auto result = upsample(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 4, 4};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 3), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 0), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 3), 4.0F);
}

TEST(UpsampleTest, SupportsNonSquareScale) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const UpsampleParams params{.scale_h = 2, .scale_w = 3};

    const auto result = upsample(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1, 4, 6};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 2), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 3), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 0), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 5), 4.0F);
}

TEST(UpsampleTest, UpsamplesEachChannelIndependently) {
    const Tensor input{Shape{1, 2, 1, 1}, std::vector<float>{2, 5}};
    const UpsampleParams params;

    const auto result = upsample(input, params);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 2, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_FLOAT_EQ(result.value()(0, 0, index / 2, index % 2), 2.0F);
        EXPECT_FLOAT_EQ(result.value()(0, 1, index / 2, index % 2), 5.0F);
    }
}

TEST(UpsampleTest, RejectsNonFourDimensionalInput) {
    const Tensor input{Shape{1, 2, 2}};
    const UpsampleParams params;

    const auto result = upsample(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("upsample"), std::string::npos);
    EXPECT_NE(result.status().message.find("rank"), std::string::npos);
}

TEST(UpsampleTest, RejectsNonPositiveScale) {
    const Tensor input{Shape{1, 1, 2, 2}};
    const UpsampleParams params{.scale_h = 0, .scale_w = 2};

    const auto result = upsample(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_NE(result.status().message.find("scale"), std::string::npos);
}

TEST(UpsampleTest, InPlaceWritesExpectedValues) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    Tensor out{Shape{1, 1, 4, 4}};
    const UpsampleParams params;

    const auto status = upsample(input, out, params);

    EXPECT_TRUE(status.ok());
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 0, 3), 2.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 3, 0), 3.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 3, 3), 4.0F);
}

TEST(UpsampleTest, InPlaceRejectsWrongOutputShape) {
    const Tensor input{Shape{1, 1, 2, 2}};
    Tensor out{Shape{1, 1, 2, 2}};
    const UpsampleParams params;

    const auto status = upsample(input, out, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
    EXPECT_NE(status.message.find("[1, 1, 4, 4]"), std::string::npos);
}

TEST(UpsampleTest, InPlaceRejectsAliasedOutput) {
    Tensor input{Shape{1, 1, 2, 2}};
    const UpsampleParams params;

    const auto status = upsample(input, input, params);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

}
