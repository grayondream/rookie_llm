#include <gtest/gtest.h>

#include <vector>

#include "common/status.h"
#include "ops/resize.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::ResizeBilinearParams;
using rookie::ops::resize_bilinear;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ResizeBilinearTest, UpsamplesTwoByTwoToFourByFour) {
    const Tensor input{Shape{1, 1, 2, 2}, std::vector<float>{1, 2, 3, 4}};
    const ResizeBilinearParams params{.out_h = 4, .out_w = 4};

    const auto result = resize_bilinear(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 1, 4, 4}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 1), 1.25F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 1, 1), 1.75F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 2, 2), 3.25F);
    EXPECT_FLOAT_EQ(result.value()(0, 0, 3, 3), 4.0F);
}

TEST(ResizeBilinearTest, BroadcastsSinglePixel) {
    const Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{7.0F}};
    const ResizeBilinearParams params{.out_h = 3, .out_w = 3};

    const auto result = resize_bilinear(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    for (std::size_t index = 0; index < result.value().numel(); ++index) {
        EXPECT_FLOAT_EQ(result.value()[index], 7.0F);
    }
}

TEST(ResizeBilinearTest, HandlesNonIntegerScale) {
    const Tensor input{Shape{1, 1, 3, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9}};
    const ResizeBilinearParams params{.out_h = 5, .out_w = 5};

    const auto result = resize_bilinear(input, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_NEAR(result.value()(0, 0, 0, 1), 1.4F, 1e-6F);
    EXPECT_NEAR(result.value()(0, 0, 1, 1), 2.6F, 1e-6F);
    EXPECT_NEAR(result.value()(0, 0, 4, 4), 9.0F, 1e-6F);
}

TEST(ResizeBilinearTest, RejectsRankThreeInput) {
    const Tensor input{Shape{1, 2, 2}};
    const ResizeBilinearParams params{.out_h = 4, .out_w = 4};

    const auto result = resize_bilinear(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ResizeBilinearTest, RejectsNonPositiveOutputSize) {
    const Tensor input{Shape{1, 1, 2, 2}};
    const ResizeBilinearParams params{.out_h = 0, .out_w = 4};

    const auto result = resize_bilinear(input, params);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

}
