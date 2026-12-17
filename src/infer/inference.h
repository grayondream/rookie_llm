#pragma once

#include <filesystem>
#include <optional>
#include <ostream>
#include <string_view>

#include "common/status.h"

namespace rookie::infer {

enum class ModelType {
    UPerNet,
    Carvana,
    FaceOcc,
};

enum class Normalization {
    None,
    ImageNet,
};

struct Crop {
    int x{0};
    int y{0};
    int width{0};
    int height{0};
};

struct Options {
    std::filesystem::path input;
    std::filesystem::path model;
    std::filesystem::path output_prefix;
    std::optional<Crop> crop;
    std::optional<Normalization> normalization;
    ModelType model_type{ModelType::UPerNet};
    int width{0};
    int height{0};
    float threshold{0.5F};
};

[[nodiscard]] std::optional<ModelType> parse_model_type(std::string_view name);

[[nodiscard]] std::string_view model_type_name(ModelType type);

[[nodiscard]] common::Status run_inference(const Options& options, std::ostream& log);

}
