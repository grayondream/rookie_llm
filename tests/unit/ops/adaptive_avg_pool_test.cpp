#include <gtest/gtest.h>

#include <vector>

#include "common/status.h"
#include "ops/adaptive_avg_pool.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::AdaptiveAvgPool2dParams;
using rookie::ops::adaptive_avg_pool2d;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(AdaptiveAvgPool2dTest, PoolsFourByFourToSingleValue) {
    const Tensor input{Shape{1, 1, 4, 4},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                          13, 14, 15, 16}};
    const AdaptiveAvgPool2dParams params{.out_h = 1, .out_w = 1};

    const auto result = adaptive_avg_pool2d(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 1, 1}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 8.5F);
}

TEST(AdaptiveAvgPool2dTest, PoolsFourByFourToTwoByTwo) {
    const Tensor input{Shape{1, 1, 4, 4},
                       std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                          13, 14, 15, 16}};
    const AdaptiveAvgPool2dParams params{.out_h = 2, .out_w = 2};

    const auto result = adaptive_avg_pool2d(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 3.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 5.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 11.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 13.5F);
}

TEST(AdaptiveAvgPool2dTest, UsesOverlappingWindowsForSixBySixOutput) {
    Tensor input{Shape{1, 1, 16, 16}};
    for (std::size_t index = 0; index < input.numel(); ++index) {
        input[index] = static_cast<float>(index + 1);
    }
    const AdaptiveAvgPool2dParams params{.out_h = 6, .out_w = 6};

    const auto result = adaptive_avg_pool2d(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 6, 6}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 18.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 20.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 58.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 5, 5), 239.0F);
}

TEST(AdaptiveAvgPool2dTest, RejectsRankThreeInput) {
    const Tensor input{Shape{1, 2, 2}};
    const AdaptiveAvgPool2dParams params{.out_h = 1, .out_w = 1};

    const auto result = adaptive_avg_pool2d(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(AdaptiveAvgPool2dTest, SupportsOutputLargerThanInput) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const AdaptiveAvgPool2dParams params{.out_h = 3, .out_w = 3};

    const auto result = adaptive_avg_pool2d(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 3, 3}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 1.5F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 0), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 2), 4.0F);
}

}
