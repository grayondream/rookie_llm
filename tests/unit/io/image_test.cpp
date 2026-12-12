#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "io/image.h"

namespace {

using rookie::common::StatusCode;
using rookie::io::ImageNormalization;
using rookie::io::logits_to_mask;
using rookie::io::rgb8_to_tensor;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(ImageTest, Rgb8ToTensorConvertsHwcToNchwAndNormalizes) {
    const std::vector<std::uint8_t> rgb{
        255, 0, 0,
        0, 255, 0,
    };

    const auto result = rgb8_to_tensor(rgb, 1, 2);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const Tensor& out = result.value();
    EXPECT_EQ(out.shape(), (Shape{1, 3, 1, 2}));
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), 1.0F);
    EXPECT_FLOAT_EQ(out(0, 1, 0, 0), 0.0F);
    EXPECT_FLOAT_EQ(out(0, 2, 0, 0), 0.0F);
    EXPECT_FLOAT_EQ(out(0, 0, 0, 1), 0.0F);
    EXPECT_FLOAT_EQ(out(0, 1, 0, 1), 1.0F);
    EXPECT_FLOAT_EQ(out(0, 2, 0, 1), 0.0F);
}

TEST(ImageTest, Rgb8ToTensorAppliesImageNetNormalization) {
    const std::vector<std::uint8_t> rgb{255, 0, 128};
    const ImageNormalization normalization{
        {0.485F, 0.456F, 0.406F},
        {0.229F, 0.224F, 0.225F},
    };

    const auto result = rgb8_to_tensor(rgb, 1, 1, normalization);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const Tensor& out = result.value();
    EXPECT_EQ(out.shape(), (Shape{1, 3, 1, 1}));
    EXPECT_FLOAT_EQ(out(0, 0, 0, 0), (1.0F - 0.485F) / 0.229F);
    EXPECT_FLOAT_EQ(out(0, 1, 0, 0), (0.0F - 0.456F) / 0.224F);
    EXPECT_FLOAT_EQ(out(0, 2, 0, 0), (128.0F / 255.0F - 0.406F) / 0.225F);
}

TEST(ImageTest, Rgb8ToTensorRejectsNonPositiveNormalizationStd) {
    const std::vector<std::uint8_t> rgb{0, 0, 0};
    const ImageNormalization normalization{{0.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 1.0F}};

    const auto result = rgb8_to_tensor(rgb, 1, 1, normalization);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, Rgb8ToTensorRejectsNonFiniteNormalization) {
    const std::vector<std::uint8_t> rgb{0, 0, 0};
    const ImageNormalization normalization{
        {0.0F, 0.0F, 0.0F},
        {1.0F, std::numeric_limits<float>::quiet_NaN(), 1.0F},
    };

    const auto result = rgb8_to_tensor(rgb, 1, 1, normalization);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, Rgb8ToTensorRejectsWrongByteCount) {
    const std::vector<std::uint8_t> rgb{0, 0};

    const auto result = rgb8_to_tensor(rgb, 1, 1);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, Rgb8ToTensorRejectsNonPositiveDimensions) {
    const std::vector<std::uint8_t> rgb;

    const auto result = rgb8_to_tensor(rgb, 0, 1);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToMaskAppliesSigmoidAndHalfThreshold) {
    Tensor logits{Shape{1, 1, 1, 3}, std::vector<float>{-1000.0F, 0.0F, 1000.0F}};

    const auto result = logits_to_mask(logits, 0.5F);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value(), (std::vector<std::uint8_t>{0, 255, 255}));
}

TEST(ImageTest, LogitsToMaskUsesProvidedThreshold) {
    Tensor logits{Shape{1, 1, 1, 2}, std::vector<float>{0.0F, 1.0F}};

    const auto result = logits_to_mask(logits, 0.6F);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value(), (std::vector<std::uint8_t>{0, 255}));
}

TEST(ImageTest, LogitsToMaskHandlesExtremeLogitsWithoutOverflow) {
    Tensor logits{Shape{1, 1, 1, 2}, std::vector<float>{-10000.0F, 10000.0F}};

    const auto result = logits_to_mask(logits, 0.5F);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value(), (std::vector<std::uint8_t>{0, 255}));
}

TEST(ImageTest, LogitsToMaskRejectsNonFiniteLogit) {
    Tensor logits{Shape{1, 1, 1, 2},
                  std::vector<float>{0.0F, std::numeric_limits<float>::quiet_NaN()}};

    const auto result = logits_to_mask(logits, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToMaskRejectsWrongShape) {
    Tensor logits{Shape{1, 2, 1, 1}, std::vector<float>{0.0F, 1.0F}};

    const auto result = logits_to_mask(logits, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ImageTest, LogitsToMaskRejectsThresholdOutOfRange) {
    Tensor logits{Shape{1, 1, 1, 1}, std::vector<float>{0.0F}};

    EXPECT_EQ(logits_to_mask(logits, -0.1F).status().code, StatusCode::InvalidArgument);
    EXPECT_EQ(logits_to_mask(logits, 1.1F).status().code, StatusCode::InvalidArgument);
}

}
