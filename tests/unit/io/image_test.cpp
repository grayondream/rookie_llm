#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "io/image.h"

namespace {

using rookie::common::StatusCode;
using rookie::io::ImageNormalization;
using rookie::io::logits_to_binary_mask;
using rookie::io::logits_to_class_mask;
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

TEST(ImageTest, LogitsToBinaryMaskUsesForegroundChannel) {
    Tensor logits{Shape{1, 2, 1, 2},
                  std::vector<float>{-1000.0F, 1000.0F, 1000.0F, -1000.0F}};

    const auto result = logits_to_binary_mask(logits, 1, 0.5F);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value(), (std::vector<std::uint8_t>{255, 0}));
}

TEST(ImageTest, LogitsToBinaryMaskRespectsThreshold) {
    Tensor logits{Shape{1, 2, 1, 2},
                  std::vector<float>{0.0F, 0.0F, 0.4F, -0.4F}};

    const auto high = logits_to_binary_mask(logits, 1, 0.6F);
    const auto low = logits_to_binary_mask(logits, 1, 0.45F);

    ASSERT_TRUE(high.ok()) << high.status().message;
    ASSERT_TRUE(low.ok()) << low.status().message;
    EXPECT_EQ(high.value(), (std::vector<std::uint8_t>{0, 0}));
    EXPECT_EQ(low.value(), (std::vector<std::uint8_t>{255, 0}));
}

TEST(ImageTest, LogitsToBinaryMaskRejectsNonFiniteLogit) {
    Tensor logits{Shape{1, 2, 1, 1},
                  std::vector<float>{0.0F, std::numeric_limits<float>::quiet_NaN()}};

    const auto result = logits_to_binary_mask(logits, 1, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToBinaryMaskRejectsWrongShape) {
    Tensor logits{Shape{1, 1, 1, 1}, std::vector<float>{0.0F}};

    const auto result = logits_to_binary_mask(logits, 1, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ImageTest, LogitsToBinaryMaskRejectsInvalidForegroundClass) {
    Tensor logits{Shape{1, 2, 1, 1}, std::vector<float>{0.0F, 1.0F}};

    const auto result = logits_to_binary_mask(logits, 2, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToBinaryMaskRejectsThresholdOutOfRange) {
    Tensor logits{Shape{1, 2, 1, 1}, std::vector<float>{0.0F, 1.0F}};

    EXPECT_EQ(logits_to_binary_mask(logits, 1, -0.1F).status().code,
              StatusCode::InvalidArgument);
    EXPECT_EQ(logits_to_binary_mask(logits, 1, 1.1F).status().code,
              StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToClassMaskUsesTargetProbability) {
    Tensor logits{Shape{1, 3, 1, 2},
                  std::vector<float>{0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 2.0F}};

    const auto result = logits_to_class_mask(logits, 1, 0.5F);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value(), (std::vector<std::uint8_t>{255, 0}));
}

TEST(ImageTest, LogitsToClassMaskRespectsThreshold) {
    Tensor logits{Shape{1, 3, 1, 1}, std::vector<float>{0.0F, 0.0F, 0.0F}};

    const auto high = logits_to_class_mask(logits, 1, 0.5F);
    const auto low = logits_to_class_mask(logits, 1, 0.3F);

    ASSERT_TRUE(high.ok()) << high.status().message;
    ASSERT_TRUE(low.ok()) << low.status().message;
    EXPECT_EQ(high.value(), (std::vector<std::uint8_t>{0}));
    EXPECT_EQ(low.value(), (std::vector<std::uint8_t>{255}));
}

TEST(ImageTest, LogitsToClassMaskRejectsInvalidTargetClass) {
    Tensor logits{Shape{1, 3, 1, 1}, std::vector<float>{0.0F, 1.0F, 2.0F}};

    const auto result = logits_to_class_mask(logits, 3, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToClassMaskRejectsNonFiniteLogit) {
    Tensor logits{Shape{1, 3, 1, 1},
                  std::vector<float>{0.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F}};

    const auto result = logits_to_class_mask(logits, 1, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
}

TEST(ImageTest, LogitsToClassMaskRejectsWrongShape) {
    Tensor logits{Shape{2, 1, 1, 1}, std::vector<float>{0.0F, 1.0F}};

    const auto result = logits_to_class_mask(logits, 0, 0.5F);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

TEST(ImageTest, LogitsToClassMaskRejectsThresholdOutOfRange) {
    Tensor logits{Shape{1, 2, 1, 1}, std::vector<float>{0.0F, 1.0F}};

    EXPECT_EQ(logits_to_class_mask(logits, 1, -0.1F).status().code,
              StatusCode::InvalidArgument);
    EXPECT_EQ(logits_to_class_mask(logits, 1, 1.1F).status().code,
              StatusCode::InvalidArgument);
}

}
