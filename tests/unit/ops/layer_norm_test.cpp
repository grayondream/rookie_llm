#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "common/status.h"
#include "ops/layer_norm.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::LayerNormParams;
using rookie::ops::layer_norm;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(LayerNormTest, NormalizesAcrossChannelsAtEachPixel) {
    const Tensor input{Shape{1, 3, 1, 1}, std::vector<float>{1.0F, 2.0F, 3.0F}};
    const Tensor weight{Shape{3}, std::vector<float>{1.0F, 1.0F, 1.0F}};
    const Tensor bias{Shape{3}, std::vector<float>{0.0F, 0.0F, 0.0F}};
    const LayerNormParams params;

    const auto result = layer_norm(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const float scale = 1.0F / std::sqrt(2.0F / 3.0F + params.eps);
    EXPECT_NEAR(result.value()(0, 0, 0, 0), -scale, 1e-5F);
    EXPECT_NEAR(result.value()(0, 1, 0, 0), 0.0F, 1e-5F);
    EXPECT_NEAR(result.value()(0, 2, 0, 0), scale, 1e-5F);
}

TEST(LayerNormTest, AppliesPerChannelWeightAndBias) {
    const Tensor input{Shape{1, 3, 1, 1}, std::vector<float>{1.0F, 2.0F, 3.0F}};
    const Tensor weight{Shape{3}, std::vector<float>{2.0F, 3.0F, 4.0F}};
    const Tensor bias{Shape{3}, std::vector<float>{0.5F, -0.5F, 1.0F}};
    const LayerNormParams params;

    const auto result = layer_norm(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const float scale = 1.0F / std::sqrt(2.0F / 3.0F + params.eps);
    EXPECT_NEAR(result.value()(0, 0, 0, 0), -scale * 2.0F + 0.5F, 1e-5F);
    EXPECT_NEAR(result.value()(0, 1, 0, 0), -0.5F, 1e-5F);
    EXPECT_NEAR(result.value()(0, 2, 0, 0), scale * 4.0F + 1.0F, 1e-5F);
}

TEST(LayerNormTest, NormalizesEachPixelIndependently) {
    const Tensor input{Shape{1, 2, 1, 2},
                       std::vector<float>{1.0F, 10.0F, 3.0F, 20.0F}};
    const Tensor weight{Shape{2}, std::vector<float>{1.0F, 1.0F}};
    const Tensor bias{Shape{2}, std::vector<float>{0.0F, 0.0F}};
    const LayerNormParams params;

    const auto result = layer_norm(input, weight, bias, params);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const float scale = 1.0F / std::sqrt(1.0F + params.eps);
    EXPECT_NEAR(result.value()(0, 0, 0, 0), -scale, 1e-5F);
    EXPECT_NEAR(result.value()(0, 1, 0, 0), scale, 1e-5F);
    EXPECT_NEAR(result.value()(0, 0, 0, 1), -scale, 1e-5F);
    EXPECT_NEAR(result.value()(0, 1, 0, 1), scale, 1e-5F);
}

TEST(LayerNormTest, RejectsNonFourDimensionalInput) {
    const Tensor input{Shape{1, 3, 4}};
    const Tensor weight{Shape{3}, std::vector<float>{1.0F, 1.0F, 1.0F}};
    const Tensor bias{Shape{3}, std::vector<float>{0.0F, 0.0F, 0.0F}};

    const auto result = layer_norm(input, weight, bias, LayerNormParams{});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(LayerNormTest, RejectsChannelMismatch) {
    const Tensor input{Shape{1, 3, 1, 1}};
    const Tensor weight{Shape{2}, std::vector<float>{1.0F, 1.0F}};
    const Tensor bias{Shape{2}, std::vector<float>{0.0F, 0.0F}};

    const auto result = layer_norm(input, weight, bias, LayerNormParams{});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(LayerNormTest, RejectsNegativeEpsilon) {
    const Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    const Tensor weight{Shape{1}, std::vector<float>{1.0F}};
    const Tensor bias{Shape{1}, std::vector<float>{0.0F}};

    const auto result =
        layer_norm(input, weight, bias, LayerNormParams{.eps = -1e-6F});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

}
