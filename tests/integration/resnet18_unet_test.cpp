#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "io/model_loader.h"
#include "io/weight_file.h"
#include "models/resnet18_unet.h"

namespace {

using rookie::common::StatusCode;
using rookie::io::WeightFile;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

float max_abs_diff(const Tensor& actual, const Tensor& expected) {
    if (actual.shape() != expected.shape()) {
        return std::numeric_limits<float>::infinity();
    }
    float max_diff = 0.0F;
    for (std::size_t index = 0; index < actual.numel(); ++index) {
        const float diff = std::abs(actual[index] - expected[index]);
        if (!std::isfinite(diff)) {
            return std::numeric_limits<float>::infinity();
        }
        max_diff = std::max(max_diff, diff);
    }
    return max_diff;
}

TEST(Resnet18UnetComparisonTest, NanDifferenceIsNotIgnored) {
    Tensor actual{Shape{1},
                  std::vector<float>{std::numeric_limits<float>::quiet_NaN()}};
    Tensor expected{Shape{1}, std::vector<float>{0.0F}};

    EXPECT_FALSE(std::isfinite(max_abs_diff(actual, expected)));
}

class Resnet18UnetIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory = "res/models/unet-tu-resnet18";
        weight_path_ = directory / "model.rkweight";
        input_path_ = directory / "input.rkiw";
        output_path_ = directory / "output.rkiw";
        if (!std::filesystem::exists(weight_path_) ||
            !std::filesystem::exists(input_path_) ||
            !std::filesystem::exists(output_path_)) {
            GTEST_SKIP() << "local model files not found; install "
                            "tools/convert/requirements.txt and "
                            "tools/convert/requirements-reference.txt, then run "
                            "tools/convert/export_smp_unet.py";
        }

        auto loaded = rookie::io::load_resnet18_unet(weight_path_.string());
        ASSERT_TRUE(loaded.ok()) << loaded.status().message;
        model_.emplace(std::move(loaded.value()));

        auto input_file = WeightFile::load(input_path_.string());
        ASSERT_TRUE(input_file.ok()) << input_file.status().message;
        const Tensor* input = input_file.value().find("input");
        ASSERT_NE(input, nullptr);
        input_.emplace(*input);

        auto output_file = WeightFile::load(output_path_.string());
        ASSERT_TRUE(output_file.ok()) << output_file.status().message;
        const Tensor* output = output_file.value().find("output");
        ASSERT_NE(output, nullptr);
        expected_.emplace(*output);
    }

    std::filesystem::path weight_path_;
    std::filesystem::path input_path_;
    std::filesystem::path output_path_;
    std::optional<rookie::models::Resnet18Unet> model_;
    std::optional<Tensor> input_;
    std::optional<Tensor> expected_;
};

TEST_F(Resnet18UnetIntegrationTest, MatchesReferenceOutput) {
    ASSERT_TRUE(model_.has_value());
    ASSERT_TRUE(input_.has_value());
    ASSERT_TRUE(expected_.has_value());

    auto actual = model_->forward(*input_);
    ASSERT_TRUE(actual.ok()) << actual.status().message;
    const Tensor& out = actual.value();
    ASSERT_EQ(out.shape(), expected_->shape());

    const float max_diff = max_abs_diff(out, *expected_);
    EXPECT_LT(max_diff, 1e-3F) << "max abs diff = " << max_diff;
}

TEST_F(Resnet18UnetIntegrationTest, RejectsInvalidInputShapes) {
    ASSERT_TRUE(model_.has_value());
    Tensor rank_three{Shape{1, 3, 256}, std::vector<float>(3 * 256, 0.0F)};
    auto result = model_->forward(rank_three);
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);

    Tensor not_divisible{Shape{1, 3, 250, 256}, std::vector<float>(250 * 256 * 3, 0.0F)};
    result = model_->forward(not_divisible);
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

}
