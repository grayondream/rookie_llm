#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "ops/batch_norm.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::BatchNormParams;
using rookie::ops::batch_norm;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(BatchNormTest, AppliesPerChannelAffine) {
    Tensor input{Shape{1, 2, 1, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F}};
    Tensor weight{Shape{2}, std::vector<float>{2.0F, 0.5F}};
    Tensor bias{Shape{2}, std::vector<float>{0.5F, -1.0F}};
    Tensor running_mean{Shape{2}, std::vector<float>{1.0F, 3.0F}};
    Tensor running_var{Shape{2}, std::vector<float>{4.0F, 0.25F}};

    const auto result =
        batch_norm(input, weight, bias, running_mean, running_var, BatchNormParams{0.0F});

    ASSERT_TRUE(result.ok()) << result.status().message;
    const Tensor& out = result.value();
    EXPECT_EQ(out.shape(), (Shape{1, 2, 1, 2}));
    EXPECT_FLOAT_EQ(out[0], 0.5F);
    EXPECT_FLOAT_EQ(out[1], 1.5F);
    EXPECT_FLOAT_EQ(out[2], -1.0F);
    EXPECT_FLOAT_EQ(out[3], 0.0F);
}

TEST(BatchNormTest, RejectsInputRankNotFour) {
    Tensor input{Shape{2, 1, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F}};
    Tensor weight{Shape{2}, std::vector<float>{1.0F, 1.0F}};
    Tensor bias{Shape{2}, std::vector<float>{0.0F, 0.0F}};
    Tensor running_mean{Shape{2}, std::vector<float>{0.0F, 0.0F}};
    Tensor running_var{Shape{2}, std::vector<float>{1.0F, 1.0F}};

    const auto result =
        batch_norm(input, weight, bias, running_mean, running_var, BatchNormParams{});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(BatchNormTest, RejectsChannelMismatch) {
    Tensor input{Shape{1, 2, 1, 1}, std::vector<float>{1.0F, 2.0F}};
    Tensor weight{Shape{1}, std::vector<float>{1.0F}};
    Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_mean{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_var{Shape{1}, std::vector<float>{1.0F}};

    const auto result =
        batch_norm(input, weight, bias, running_mean, running_var, BatchNormParams{});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(BatchNormTest, RejectsNegativeVariance) {
    Tensor input{Shape{1, 2, 1, 1}, std::vector<float>{1.0F, 2.0F}};
    Tensor weight{Shape{2}, std::vector<float>{1.0F, 1.0F}};
    Tensor bias{Shape{2}, std::vector<float>{0.0F, 0.0F}};
    Tensor running_mean{Shape{2}, std::vector<float>{0.0F, 0.0F}};
    Tensor running_var{Shape{2}, std::vector<float>{1.0F, -1.0F}};

    const auto result =
        batch_norm(input, weight, bias, running_mean, running_var, BatchNormParams{});

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(BatchNormTest, RejectsOutputAlias) {
    Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    Tensor weight{Shape{1}, std::vector<float>{1.0F}};
    Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_mean{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_var{Shape{1}, std::vector<float>{1.0F}};

    const auto status =
        batch_norm(input, weight, bias, running_mean, running_var, input, BatchNormParams{});

    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
}

TEST(BatchNormTest, AcceptsZeroVarianceWithEpsilon) {
    Tensor input{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    Tensor weight{Shape{1}, std::vector<float>{1.0F}};
    Tensor bias{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_mean{Shape{1}, std::vector<float>{0.0F}};
    Tensor running_var{Shape{1}, std::vector<float>{0.0F}};

    const auto result =
        batch_norm(input, weight, bias, running_mean, running_var, BatchNormParams{1e-5F});

    ASSERT_TRUE(result.ok()) << result.status().message;
    const float value = result.value()[0];
    EXPECT_TRUE(std::isfinite(value));
    EXPECT_NEAR(value, 1.0F / std::sqrt(1e-5F), 1e-2F);
}

}
