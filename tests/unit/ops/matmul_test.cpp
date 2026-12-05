#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/status.h"
#include "ops/matmul.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::matmul;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(MatmulTest, MultipliesKnownMatrices) {
    const Tensor lhs{Shape{2, 3}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}};
    const Tensor rhs{Shape{3, 2}, std::vector<float>{7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F}};

    const auto result = matmul(lhs, rhs);

    ASSERT_TRUE(result.ok());
    const Tensor& product = result.value();
    const Shape expected_shape{2, 2};
    EXPECT_EQ(product.shape(), expected_shape);
    EXPECT_EQ(product.numel(), 4U);
    EXPECT_FLOAT_EQ(product(0, 0), 58.0F);
    EXPECT_FLOAT_EQ(product(0, 1), 64.0F);
    EXPECT_FLOAT_EQ(product(1, 0), 139.0F);
    EXPECT_FLOAT_EQ(product(1, 1), 154.0F);
}

TEST(MatmulTest, SupportsOneByOneMatrices) {
    const Tensor lhs{Shape{1, 1}, std::vector<float>{2.0F}};
    const Tensor rhs{Shape{1, 1}, std::vector<float>{3.0F}};

    const auto result = matmul(lhs, rhs);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{1, 1};
    EXPECT_EQ(result.value().shape(), expected_shape);
    EXPECT_FLOAT_EQ(result.value()(0, 0), 6.0F);
}

TEST(MatmulTest, ZeroInnerDimensionProducesZeros) {
    const Tensor lhs{Shape{2, 0}};
    const Tensor rhs{Shape{0, 3}};

    const auto result = matmul(lhs, rhs);

    ASSERT_TRUE(result.ok());
    const Shape expected_shape{2, 3};
    EXPECT_EQ(result.value().shape(), expected_shape);
    for (const float value : result.value().data()) {
        EXPECT_FLOAT_EQ(value, 0.0F);
    }
}

TEST(MatmulTest, RejectsNonMatrixLhs) {
    const Tensor lhs{Shape{2, 3, 1}};
    const Tensor rhs{Shape{1, 2}};

    const auto result = matmul(lhs, rhs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("matmul"), std::string::npos);
    EXPECT_NE(result.status().message.find("rank"), std::string::npos);
}

TEST(MatmulTest, RejectsNonMatrixRhs) {
    const Tensor lhs{Shape{2, 3}};
    const Tensor rhs{Shape{3, 2, 1}};

    const auto result = matmul(lhs, rhs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("matmul"), std::string::npos);
}

TEST(MatmulTest, RejectsInnerDimensionMismatch) {
    const Tensor lhs{Shape{2, 3}};
    const Tensor rhs{Shape{2, 2}};

    const auto result = matmul(lhs, rhs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
    EXPECT_NE(result.status().message.find("[2, 3]"), std::string::npos);
    EXPECT_NE(result.status().message.find("[2, 2]"), std::string::npos);
}

TEST(MatmulTest, WritesIntoProvidedOutput) {
    const Tensor lhs{Shape{2, 3}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}};
    const Tensor rhs{Shape{3, 2}, std::vector<float>{7.0F, 8.0F, 9.0F, 10.0F, 11.0F, 12.0F}};
    Tensor out{Shape{2, 2}};

    const auto status = matmul(lhs, rhs, out);

    EXPECT_TRUE(status.ok());
    EXPECT_FLOAT_EQ(out(0, 0), 58.0F);
    EXPECT_FLOAT_EQ(out(0, 1), 64.0F);
    EXPECT_FLOAT_EQ(out(1, 0), 139.0F);
    EXPECT_FLOAT_EQ(out(1, 1), 154.0F);
}

TEST(MatmulTest, InPlaceRejectsWrongOutputShape) {
    const Tensor lhs{Shape{2, 3}};
    const Tensor rhs{Shape{3, 2}};
    Tensor out{Shape{2, 3}};

    const auto status = matmul(lhs, rhs, out);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
    EXPECT_NE(status.message.find("[2, 2]"), std::string::npos);
}

TEST(MatmulTest, InPlaceRejectsAliasedOutput) {
    Tensor lhs{Shape{2, 2}, std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F}};

    const auto status = matmul(lhs, lhs, lhs);

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

}
