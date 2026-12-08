#include <gtest/gtest.h>

#include <vector>

#include "ops/elementwise.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::add;
using rookie::ops::add_inplace;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ElementwiseTest, AddsSameShapeTensors) {
    Tensor lhs{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    Tensor rhs{Shape{1, 2, 2, 2}, std::vector<float>{10, 11, 12, 13, 14, 15, 16, 17}};

    const auto result = add(lhs, rhs);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const Tensor& out = result.value();
    EXPECT_EQ(out.shape(), (Shape{1, 2, 2, 2}));
    for (std::size_t index = 0; index < out.numel(); ++index) {
        EXPECT_FLOAT_EQ(out[index], lhs[index] + rhs[index]);
    }
}

TEST(ElementwiseTest, AddsInPlace) {
    Tensor lhs{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    Tensor rhs{Shape{1, 2, 2, 2}, std::vector<float>{10, 11, 12, 13, 14, 15, 16, 17}};

    const auto status = add_inplace(lhs, rhs);

    ASSERT_TRUE(status.ok()) << status.message;
    for (std::size_t index = 0; index < lhs.numel(); ++index) {
        EXPECT_FLOAT_EQ(lhs[index], static_cast<float>(1 + 10 + static_cast<int>(index) * 2));
    }
}

TEST(ElementwiseTest, RejectsShapeMismatch) {
    Tensor lhs{Shape{1, 2, 2, 2}, std::vector<float>(8, 1.0F)};
    Tensor rhs{Shape{1, 2, 3, 2}, std::vector<float>(12, 1.0F)};

    const auto result = add(lhs, rhs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ElementwiseTest, RejectsRankMismatch) {
    Tensor lhs{Shape{2, 2, 2}, std::vector<float>(8, 1.0F)};
    Tensor rhs{Shape{1, 2, 2, 2}, std::vector<float>(8, 1.0F)};

    const auto result = add(lhs, rhs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ElementwiseTest, AllowsSelfAddInPlace) {
    Tensor value{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};

    const auto status = add_inplace(value, value);

    ASSERT_TRUE(status.ok()) << status.message;
    for (std::size_t index = 0; index < value.numel(); ++index) {
        EXPECT_FLOAT_EQ(value[index], static_cast<float>((index + 1) * 2));
    }
}

}
