#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "ui/model_catalog.h"

namespace {

using rookie::ui::ModelInfo;
using rookie::ui::find_model_info;
using rookie::ui::model_architecture_lines;
using rookie::ui::model_display_name;
using rookie::ui::supported_models;

bool contains_any(const std::vector<std::string>& lines, const std::string& needle) {
    for (const std::string& line : lines) {
        if (line.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

TEST(ModelCatalogTest, ListsSupportedModelsWithDefaults) {
    const std::vector<ModelInfo>& models = supported_models();
    ASSERT_EQ(models.size(), 3U);
    EXPECT_EQ(models[0].type, "upernet");
    EXPECT_EQ(models[1].type, "carvana");
    EXPECT_EQ(models[2].type, "faceocc");
    const ModelInfo* upernet = find_model_info("upernet");
    ASSERT_NE(upernet, nullptr);
    EXPECT_EQ(upernet->display_name, "UPerNet ConvNeXt-Base");
    EXPECT_EQ(upernet->default_path, "res/models/upernet-convnext-base/model.rkweight");
    EXPECT_EQ(upernet->default_width, 512);
    EXPECT_EQ(upernet->default_height, 512);
    EXPECT_EQ(upernet->normalization, "ImageNet");
    const ModelInfo* carvana = find_model_info("carvana");
    ASSERT_NE(carvana, nullptr);
    EXPECT_EQ(carvana->default_width, 288);
    EXPECT_EQ(carvana->default_height, 160);
    EXPECT_EQ(carvana->normalization, "RGB [0,1]");
    const ModelInfo* faceocc = find_model_info("faceocc");
    ASSERT_NE(faceocc, nullptr);
    EXPECT_EQ(faceocc->default_width, 512);
    EXPECT_EQ(faceocc->default_height, 288);
    EXPECT_EQ(faceocc->normalization, "ImageNet");
    EXPECT_EQ(model_display_name("faceocc"), "FaceOcc ResNet18 UNet");
    EXPECT_EQ(model_display_name("unknown"), "unknown");
}

TEST(ModelCatalogTest, ProvidesCompleteArchitectureDescriptions) {
    const std::vector<std::string> upernet = model_architecture_lines("upernet");
    ASSERT_GT(upernet.size(), 10U);
    EXPECT_TRUE(contains_any(upernet, "ConvNeXt-Base"));
    EXPECT_TRUE(contains_any(upernet, "3 x ConvNeXt Block"));
    EXPECT_TRUE(contains_any(upernet, "27 x ConvNeXt Block"));
    EXPECT_TRUE(contains_any(upernet, "PSP Module"));
    EXPECT_TRUE(contains_any(upernet, "150"));
    EXPECT_TRUE(contains_any(upernet, "class 20"));

    const std::vector<std::string> carvana = model_architecture_lines("carvana");
    ASSERT_GT(carvana.size(), 8U);
    EXPECT_TRUE(contains_any(carvana, "DoubleConv"));
    EXPECT_TRUE(contains_any(carvana, "ConvTranspose2d"));
    EXPECT_TRUE(contains_any(carvana, "64->2"));
    EXPECT_TRUE(contains_any(carvana, "class 1"));

    const std::vector<std::string> faceocc = model_architecture_lines("faceocc");
    ASSERT_GT(faceocc.size(), 8U);
    EXPECT_TRUE(contains_any(faceocc, "ResNet18"));
    EXPECT_TRUE(contains_any(faceocc, "BasicBlock"));
    EXPECT_TRUE(contains_any(faceocc, "Decoder"));
    EXPECT_TRUE(contains_any(faceocc, "16->1"));
}

TEST(ModelCatalogTest, UnknownModelHasNoInfoOrArchitecture) {
    EXPECT_EQ(find_model_info("unknown"), nullptr);
    EXPECT_EQ(find_model_info(""), nullptr);
    EXPECT_TRUE(model_architecture_lines("unknown").empty());
    EXPECT_TRUE(model_architecture_lines("").empty());
}

}
