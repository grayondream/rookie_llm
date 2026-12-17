#include <cmath>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "infer/inference.h"

namespace {

constexpr const char* kDefaultUPerNetModel =
    "res/models/upernet-convnext-base/model.rkweight";
constexpr const char* kDefaultCarvanaModel = "res/models/carvana/model.rkweight";
constexpr const char* kDefaultFaceOccModel = "res/models/faceocc/model.rkweight";
constexpr int kDefaultUPerNetWidth = 512;
constexpr int kDefaultUPerNetHeight = 512;
constexpr int kDefaultCarvanaWidth = 288;
constexpr int kDefaultCarvanaHeight = 160;
constexpr int kDefaultFaceOccWidth = 512;
constexpr int kDefaultFaceOccHeight = 288;
constexpr float kDefaultThreshold = 0.5F;

using rookie::infer::Crop;
using rookie::infer::ModelType;
using rookie::infer::Normalization;
using Options = rookie::infer::Options;

struct ParseResult {
    std::optional<Options> options;
    bool help{false};
    std::string error;
};

void print_usage(std::ostream& stream) {
    stream << "Usage: rookie_app --input <image> [options]\n"
              "\n"
              "Options:\n"
              "  --input <path>          Input image path (required)\n"
              "  --model-type <type>     upernet, carvana, or faceocc (default: upernet)\n"
              "  --model <path>          RKIW model path (default: "
           << kDefaultUPerNetModel
           << ")\n"
              "  --output-prefix <path>  Prefix for output files (default: "
              "res/result/<input-stem>)\n"
              "  --crop <x,y,w,h>        Crop before preprocessing (optional)\n"
              "  --normalization <mode>  none or imagenet (default: upernet/faceocc="
              "imagenet, carvana=none)\n"
              "  --width <int>           Model input width, multiple of 32 (default: "
           << kDefaultUPerNetWidth
           << ")\n"
              "  --height <int>          Model input height, multiple of 32 (default: "
           << kDefaultUPerNetHeight
           << ")\n"
              "  --threshold <float>     Mask threshold in [0,1]; UPerNet uses class-20 "
              "probability (default: "
           << kDefaultThreshold
           << ")\n"
              "  -h, --help              Show this help\n";
}

bool parse_int(std::string_view text, int& value) {
    try {
        std::size_t position = 0;
        const int parsed = std::stoi(std::string(text), &position);
        if (position != text.size()) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_float(std::string_view text, float& value) {
    try {
        std::size_t position = 0;
        const float parsed = std::stof(std::string(text), &position);
        if (position != text.size() || !std::isfinite(parsed)) {
            return false;
        }
        value = parsed;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_crop(std::string_view text, Crop& crop) {
    int values[4]{};
    std::size_t begin = 0;
    for (int index = 0; index < 4; ++index) {
        const std::size_t end = text.find(',', begin);
        const std::string_view part =
            text.substr(begin, end == std::string_view::npos ? text.size() - begin
                                                             : end - begin);
        if (!parse_int(part, values[index])) {
            return false;
        }
        if (index < 3) {
            if (end == std::string_view::npos) {
                return false;
            }
            begin = end + 1;
        } else if (end != std::string_view::npos) {
            return false;
        }
    }
    if (values[0] < 0 || values[1] < 0 || values[2] <= 0 || values[3] <= 0) {
        return false;
    }
    crop = Crop{values[0], values[1], values[2], values[3]};
    return true;
}

ParseResult parse_options(int argc, char** argv) {
    ParseResult result;
    Options options;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "-h" || argument == "--help") {
            result.help = true;
            return result;
        }

        auto next_value = [&](std::string_view name) -> std::optional<std::string> {
            if (index + 1 >= argc) {
                result.error = "missing value for " + std::string(name);
                return std::nullopt;
            }
            return std::string(argv[++index]);
        };

        if (argument == "--input") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            options.input = *value;
        } else if (argument == "--model-type") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            if (*value == "upernet") {
                options.model_type = ModelType::UPerNet;
            } else if (*value == "carvana") {
                options.model_type = ModelType::Carvana;
            } else if (*value == "faceocc") {
                options.model_type = ModelType::FaceOcc;
            } else {
                result.error = "--model-type must be upernet, carvana, or faceocc";
                return result;
            }
        } else if (argument == "--model") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            options.model = *value;
        } else if (argument == "--output-prefix") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            options.output_prefix = *value;
        } else if (argument == "--crop") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            Crop crop;
            if (!parse_crop(*value, crop)) {
                result.error = "invalid value for --crop; expected x,y,w,h";
                return result;
            }
            options.crop = crop;
        } else if (argument == "--normalization") {
            auto value = next_value(argument);
            if (!value) {
                return result;
            }
            if (*value == "none") {
                options.normalization = Normalization::None;
            } else if (*value == "imagenet") {
                options.normalization = Normalization::ImageNet;
            } else {
                result.error = "--normalization must be none or imagenet";
                return result;
            }
        } else if (argument == "--width") {
            auto value = next_value(argument);
            if (!value || !parse_int(*value, options.width)) {
                result.error = "invalid value for --width";
                return result;
            }
        } else if (argument == "--height") {
            auto value = next_value(argument);
            if (!value || !parse_int(*value, options.height)) {
                result.error = "invalid value for --height";
                return result;
            }
        } else if (argument == "--threshold") {
            auto value = next_value(argument);
            if (!value || !parse_float(*value, options.threshold)) {
                result.error = "invalid value for --threshold";
                return result;
            }
        } else {
            result.error = "unknown argument: " + argument;
            return result;
        }
    }

    if (options.input.empty()) {
        result.error = "--input is required";
        return result;
    }
    if (options.model.empty()) {
        switch (options.model_type) {
            case ModelType::UPerNet:
                options.model = kDefaultUPerNetModel;
                break;
            case ModelType::Carvana:
                options.model = kDefaultCarvanaModel;
                break;
            case ModelType::FaceOcc:
                options.model = kDefaultFaceOccModel;
                break;
        }
    }
    if (!options.normalization) {
        options.normalization = options.model_type == ModelType::Carvana
                                    ? Normalization::None
                                    : Normalization::ImageNet;
    }
    if (options.width == 0) {
        switch (options.model_type) {
            case ModelType::UPerNet:
                options.width = kDefaultUPerNetWidth;
                break;
            case ModelType::Carvana:
                options.width = kDefaultCarvanaWidth;
                break;
            case ModelType::FaceOcc:
                options.width = kDefaultFaceOccWidth;
                break;
        }
    }
    if (options.height == 0) {
        switch (options.model_type) {
            case ModelType::UPerNet:
                options.height = kDefaultUPerNetHeight;
                break;
            case ModelType::Carvana:
                options.height = kDefaultCarvanaHeight;
                break;
            case ModelType::FaceOcc:
                options.height = kDefaultFaceOccHeight;
                break;
        }
    }
    if (options.width <= 0 || options.width % 32 != 0) {
        result.error = "--width must be a positive multiple of 32";
        return result;
    }
    if (options.height <= 0 || options.height % 32 != 0) {
        result.error = "--height must be a positive multiple of 32";
        return result;
    }
    if (options.threshold < 0.0F || options.threshold > 1.0F) {
        result.error = "--threshold must be in [0, 1]";
        return result;
    }

    result.options = std::move(options);
    return result;
}

}

int main(int argc, char** argv) {
    const ParseResult parsed = parse_options(argc, argv);
    if (parsed.help) {
        print_usage(std::cout);
        return 0;
    }
    if (!parsed.error.empty()) {
        std::cerr << "error: " << parsed.error << "\n\n";
        print_usage(std::cerr);
        return 2;
    }

    try {
        std::ostringstream log;
        const auto status = rookie::infer::run_inference(*parsed.options, log);
        std::cout << log.str();
        if (!status.ok()) {
            std::cerr << "error: " << status.message << '\n';
            return 1;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
