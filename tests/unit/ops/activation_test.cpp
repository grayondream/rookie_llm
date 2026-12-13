#include <gtest/gtest.h>

#include <vector>

#include "ops/activation.h"
#include "tensor/tensor.h"

namespace {

using rookie::ops::gelu;
using rookie::ops::relu;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ReluTest, ClampsNegativeValuesToZero) {
    const Tensor input{Shape{1, 2, 2, 2},
                       std::vector<float>{-1, 0, 2, -3, 4, -5, 0.5F, -0.5F}};

    const auto result = relu(input);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 2, 2, 2};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 0), 4.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 1), 0.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 1, 0), 0.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 1, 1), 0.0F);
}

TEST(GeluTest, MatchesExactGeluValues) {
    const Tensor input{Shape{1, 4, 1, 1}, std::vector<float>{0.0F, 1.0F, -1.0F, 2.0F}};

    const auto result = gelu(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_NEAR(result.value()(0, 0, 0, 0), 0.0F, 1e-6F);
    EXPECT_NEAR(result.value()(0, 1, 0, 0), 0.8413447F, 1e-6F);
    EXPECT_NEAR(result.value()(0, 2, 0, 0), -0.1586553F, 1e-6F);
    EXPECT_NEAR(result.value()(0, 3, 0, 0), 1.9544997F, 1e-6F);
}

TEST(GeluTest, SaturatesForLargeInputs) {
    const Tensor input{Shape{1, 2, 1, 1}, std::vector<float>{10.0F, -10.0F}};

    const auto result = gelu(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_NEAR(result.value()(0, 0, 0, 0), 10.0F, 1e-5F);
    EXPECT_NEAR(result.value()(0, 1, 0, 0), 0.0F, 1e-5F);
}

TEST(ReluTest, PreservesNonNegativeValues) {
    const Tensor input{Shape{4}, std::vector<float>{-2, 0, 1, 3}};

    const auto result = relu(input);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{4};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()[0], 0.0F);
    EXPECT_FLOAT_EQ(result.value()[1], 0.0F);
    EXPECT_FLOAT_EQ(result.value()[2], 1.0F);
    EXPECT_FLOAT_EQ(result.value()[3], 3.0F);
}

}
