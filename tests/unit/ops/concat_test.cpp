#include <gtest/gtest.h>

#include <vector>

#include "ops/concat.h"

namespace {

using rookie::common::StatusCode;
using rookie::ops::concat_channels;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ConcatTest, ConcatenatesChannels) {
    Tensor first{Shape{1, 2, 2, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}};
    Tensor second{Shape{1, 3, 2, 2},
                  std::vector<float>{9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}};

    const auto result = concat_channels(first, second);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const Tensor& out = result.value();
    EXPECT_EQ(out.shape(), (Shape{1, 5, 2, 2}));
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(out(0, 1, 0, 0), 5.0F);
    EXPECT_FLOAT_EQ(out(0, 2, 0, 0), 9.0F);
    EXPECT_FLOAT_EQ(out(0, 3, 0, 0), 13.0F);
    EXPECT_FLOAT_EQ(out(0, 4, 0, 0), 17.0F);
}

TEST(ConcatTest, ConcatenatesMoreThanTwoTensors) {
    Tensor first{Shape{1, 1, 1, 1}, std::vector<float>{1.0F}};
    Tensor second{Shape{1, 2, 1, 1}, std::vector<float>{2.0F, 3.0F}};
    Tensor third{Shape{1, 1, 1, 1}, std::vector<float>{4.0F}};
    const std::vector<const Tensor*> inputs{&first, &second, &third};

    const auto result = concat_channels(inputs);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 4, 1, 1}));
    EXPECT_FLOAT_EQ(result.value()(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 1, 0, 0), 2.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 2, 0, 0), 3.0F);
    EXPECT_FLOAT_EQ(result.value()(0, 3, 0, 0), 4.0F);
}

TEST(ConcatTest, RejectsEmptyTensorList) {
    const std::vector<const Tensor*> inputs;

    const auto result = concat_channels(inputs);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ConcatTest, RejectsRankNotFour) {
    Tensor first{Shape{2, 2, 2}, std::vector<float>(8, 1.0F)};
    Tensor second{Shape{2, 2, 2}, std::vector<float>(8, 1.0F)};

    const auto result = concat_channels(first, second);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ConcatTest, RejectsBatchMismatch) {
    Tensor first{Shape{1, 2, 2, 2}, std::vector<float>(8, 1.0F)};
    Tensor second{Shape{2, 2, 2, 2}, std::vector<float>(16, 1.0F)};

    const auto result = concat_channels(first, second);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ConcatTest, RejectsSpatialMismatch) {
    Tensor first{Shape{1, 2, 2, 2}, std::vector<float>(8, 1.0F)};
    Tensor second{Shape{1, 2, 3, 2}, std::vector<float>(12, 1.0F)};

    const auto result = concat_channels(first, second);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

}
