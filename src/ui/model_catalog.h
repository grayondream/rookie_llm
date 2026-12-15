#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace rookie::ui {

struct ModelInfo {
    std::string type;
    std::string display_name;
    std::string default_path;
    int default_width{0};
    int default_height{0};
    std::string normalization;
    std::vector<std::string> architecture_lines;
};

[[nodiscard]] const std::vector<ModelInfo>& supported_models();

[[nodiscard]] const ModelInfo* find_model_info(std::string_view type);

[[nodiscard]] std::string model_display_name(std::string_view type);

[[nodiscard]] std::vector<std::string> model_architecture_lines(
    std::string_view type);

}
