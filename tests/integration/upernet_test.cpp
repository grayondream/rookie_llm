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
#include "models/upernet.h"

namespace {

using rookie::io::WeightFile;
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

class UperNetIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory = "res/models/upernet-convnext-base";
        weight_path_ = directory / "model.rkweight";
        input_path_ = directory / "reference_input.rkiw";
        features_path_ = directory / "reference_features.rkiw";
        output_path_ = directory / "reference_output.rkiw";
        if (!std::filesystem::exists(weight_path_) ||
            !std::filesystem::exists(input_path_) ||
            !std::filesystem::exists(features_path_) ||
            !std::filesystem::exists(output_path_)) {
            GTEST_SKIP() << "local UPerNet model files not found; run "
                            "tools/convert/export_upernet.py --export-reference";
        }

        auto loaded = rookie::io::load_upernet(weight_path_.string());
        ASSERT_TRUE(loaded.ok()) << loaded.status().message;
        model_.emplace(std::move(loaded.value()));

        auto input_file = WeightFile::load(input_path_.string());
        ASSERT_TRUE(input_file.ok()) << input_file.status().message;
        const Tensor* input = input_file.value().find("input");
        ASSERT_NE(input, nullptr);
        input_.emplace(*input);

        auto features_file = WeightFile::load(features_path_.string());
        ASSERT_TRUE(features_file.ok()) << features_file.status().message;
        for (int stage = 1; stage <= 4; ++stage) {
            const Tensor* feature =
                features_file.value().find("stage" + std::to_string(stage));
            ASSERT_NE(feature, nullptr);
            expected_features_.emplace_back(*feature);
        }

        auto output_file = WeightFile::load(output_path_.string());
        ASSERT_TRUE(output_file.ok()) << output_file.status().message;
        const Tensor* output = output_file.value().find("output");
        ASSERT_NE(output, nullptr);
        expected_output_.emplace(*output);
    }

    std::filesystem::path weight_path_;
    std::filesystem::path input_path_;
    std::filesystem::path features_path_;
    std::filesystem::path output_path_;
    std::optional<rookie::models::UPerNet> model_;
    std::optional<Tensor> input_;
    std::vector<Tensor> expected_features_;
    std::optional<Tensor> expected_output_;
};

TEST_F(UperNetIntegrationTest, MatchesReferenceBackboneFeatures) {
    ASSERT_TRUE(model_.has_value());
    ASSERT_TRUE(input_.has_value());
    ASSERT_EQ(expected_features_.size(), 4U);

    auto features = model_->backbone.forward(*input_);
    ASSERT_TRUE(features.ok()) << features.status().message;
    for (std::size_t index = 0; index < 4; ++index) {
        const float diff = max_abs_diff(features.value()[index], expected_features_[index]);
        EXPECT_LT(diff, 1e-2F) << "stage" << (index + 1) << " max abs diff = " << diff;
    }
}

TEST_F(UperNetIntegrationTest, MatchesReferenceLogits) {
    ASSERT_TRUE(model_.has_value());
    ASSERT_TRUE(input_.has_value());
    ASSERT_TRUE(expected_output_.has_value());

    auto actual = model_->forward(*input_);
    ASSERT_TRUE(actual.ok()) << actual.status().message;
    ASSERT_EQ(actual.value().shape(), expected_output_->shape());
    const float diff = max_abs_diff(actual.value(), *expected_output_);
    EXPECT_LT(diff, 2e-2F) << "max abs diff = " << diff;
}

}
