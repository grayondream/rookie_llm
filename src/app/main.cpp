#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "io/image.h"
#include "io/model_loader.h"
#include "tensor/shape.h"
#include "tensor/tensor.h"

namespace {

constexpr const char* kDefaultOutputDirectory = "res/result";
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
constexpr int kUPerNetCarClass = 20;

enum class Normalization {
    None,
    ImageNet,
};

enum class ModelType {
    UPerNet,
    Carvana,
    FaceOcc,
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
    float threshold{kDefaultThreshold};
};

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

std::string_view model_type_name(ModelType type) {
    switch (type) {
        case ModelType::UPerNet:
            return "UPerNet";
        case ModelType::Carvana:
            return "Carvana";
        case ModelType::FaceOcc:
            return "FaceOcc";
    }
    return "Unknown";
}

std::filesystem::path mask_path_for(const std::filesystem::path& prefix) {
    return std::filesystem::path(prefix.string() + "_mask.png");
}

std::filesystem::path overlay_path_for(const std::filesystem::path& prefix) {
    return std::filesystem::path(prefix.string() + "_overlay.png");
}

cv::Mat load_rgb(const std::filesystem::path& path) {
    const cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("failed to read image: " + path.string());
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return rgb;
}

struct Letterboxed {
    cv::Mat rgb;
    int left{0};
    int top{0};
    int content_width{0};
    int content_height{0};
};

Letterboxed letterbox(const cv::Mat& rgb, int target_width, int target_height) {
    const double scale = std::min(static_cast<double>(target_width) / rgb.cols,
                                  static_cast<double>(target_height) / rgb.rows);
    const int content_width =
        std::min(target_width, std::max(1, static_cast<int>(std::lround(rgb.cols * scale))));
    const int content_height =
        std::min(target_height, std::max(1, static_cast<int>(std::lround(rgb.rows * scale))));

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(content_width, content_height), 0.0, 0.0,
               scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR);

    const int left = (target_width - content_width) / 2;
    const int right = target_width - content_width - left;
    const int top = (target_height - content_height) / 2;
    const int bottom = target_height - content_height - top;

    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(0, 0, 0));
    if (!padded.isContinuous()) {
        padded = padded.clone();
    }
    return Letterboxed{std::move(padded), left, top, content_width, content_height};
}

void ensure_parent_directory(const std::filesystem::path& path) {
    const std::filesystem::path parent = path.parent_path();
    if (parent.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
        throw std::runtime_error("failed to create output directory " + parent.string() +
                                 ": " + error.message());
    }
}

int run(const Options& options) {
    if (!std::filesystem::exists(options.input)) {
        throw std::runtime_error("input image does not exist: " + options.input.string());
    }
    if (!std::filesystem::exists(options.model)) {
        throw std::runtime_error("model file does not exist: " + options.model.string());
    }

    std::cout << "loading model: " << options.model << '\n';
    std::optional<rookie::models::UPerNet> upernet_model;
    std::optional<rookie::models::CarvanaUnet> carvana_model;
    std::optional<rookie::models::Resnet18Unet> faceocc_model;
    if (options.model_type == ModelType::UPerNet) {
        auto loaded = rookie::io::load_upernet(options.model.string());
        if (!loaded.ok()) {
            throw std::runtime_error("failed to load model: " + loaded.status().message);
        }
        upernet_model.emplace(std::move(loaded.value()));
    } else if (options.model_type == ModelType::Carvana) {
        auto loaded = rookie::io::load_carvana_unet(options.model.string());
        if (!loaded.ok()) {
            throw std::runtime_error("failed to load model: " + loaded.status().message);
        }
        carvana_model.emplace(std::move(loaded.value()));
    } else {
        auto loaded = rookie::io::load_resnet18_unet(options.model.string());
        if (!loaded.ok()) {
            throw std::runtime_error("failed to load model: " + loaded.status().message);
        }
        faceocc_model.emplace(std::move(loaded.value()));
    }

    const cv::Mat rgb = load_rgb(options.input);
    cv::Mat source = rgb;
    cv::Rect crop_rect{0, 0, rgb.cols, rgb.rows};
    if (options.crop) {
        const Crop& crop = *options.crop;
        if (crop.x + crop.width > rgb.cols || crop.y + crop.height > rgb.rows) {
            throw std::runtime_error("crop rectangle is outside the image");
        }
        crop_rect = cv::Rect{crop.x, crop.y, crop.width, crop.height};
        source = rgb(crop_rect);
    }
    Letterboxed letterboxed;
    if (options.model_type == ModelType::UPerNet) {
        const double scale = std::min(static_cast<double>(options.width) / source.cols,
                                      static_cast<double>(options.height) / source.rows);
        const int interpolation = scale < 1.0 ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::Mat stretched;
        cv::resize(source, stretched, cv::Size(options.width, options.height), 0.0, 0.0,
                   interpolation);
        if (!stretched.isContinuous()) {
            stretched = stretched.clone();
        }
        letterboxed = Letterboxed{std::move(stretched), 0, 0, options.width,
                                  options.height};
    } else {
        letterboxed = letterbox(source, options.width, options.height);
    }

    rookie::io::ImageNormalization normalization;
    if (options.normalization.value() == Normalization::ImageNet) {
        normalization.mean = {0.485F, 0.456F, 0.406F};
        normalization.std = {0.229F, 0.224F, 0.225F};
    }

    const auto input_tensor = rookie::io::rgb8_to_tensor(
        std::span<const std::uint8_t>(letterboxed.rgb.data,
                                     letterboxed.rgb.total() * letterboxed.rgb.channels()),
        options.height, options.width, normalization);
    if (!input_tensor.ok()) {
        throw std::runtime_error("failed to preprocess image: " +
                                 input_tensor.status().message);
    }

    std::cout << "running " << model_type_name(options.model_type) << " on "
              << options.width << 'x' << options.height << " (content "
              << letterboxed.content_width << 'x' << letterboxed.content_height << " at "
              << letterboxed.left << ',' << letterboxed.top << ")\n";
    rookie::common::Result<rookie::tensor::Tensor> forward =
        rookie::common::Status::error(rookie::common::StatusCode::Internal, "no model");
    if (options.model_type == ModelType::UPerNet) {
        forward = upernet_model->forward(input_tensor.value());
    } else if (options.model_type == ModelType::Carvana) {
        forward = carvana_model->forward(input_tensor.value());
    } else {
        forward = faceocc_model->forward(input_tensor.value());
    }
    if (!forward.ok()) {
        throw std::runtime_error("model forward failed: " + forward.status().message);
    }

    const rookie::tensor::Tensor& logits = forward.value();
    const int output_channels = options.model_type == ModelType::UPerNet
                                    ? 150
                                    : (options.model_type == ModelType::Carvana ? 2 : 1);
    const rookie::tensor::Shape expected_shape{1, output_channels, options.height,
                                               options.width};
    if (logits.shape() != expected_shape) {
        throw std::runtime_error("unexpected model output shape");
    }

    std::optional<std::vector<std::uint8_t>> mask_values;
    if (options.model_type == ModelType::UPerNet) {
        auto mask = rookie::io::logits_to_class_mask(logits, kUPerNetCarClass,
                                                     options.threshold);
        if (!mask.ok()) {
            throw std::runtime_error("failed to postprocess logits: " +
                                     mask.status().message);
        }
        mask_values.emplace(std::move(mask.value()));
    } else if (options.model_type == ModelType::Carvana) {
        auto mask = rookie::io::logits_to_binary_mask(logits, 1, options.threshold);
        if (!mask.ok()) {
            throw std::runtime_error("failed to postprocess logits: " +
                                     mask.status().message);
        }
        mask_values.emplace(std::move(mask.value()));
    } else {
        auto mask = rookie::io::logits_to_mask(logits, options.threshold);
        if (!mask.ok()) {
            throw std::runtime_error("failed to postprocess logits: " +
                                     mask.status().message);
        }
        mask_values.emplace(std::move(mask.value()));
    }
    cv::Mat target_mask(options.height, options.width, CV_8UC1, mask_values->data());

    const cv::Rect content{letterboxed.left, letterboxed.top, letterboxed.content_width,
                           letterboxed.content_height};
    const cv::Mat content_mask = target_mask(content);
    cv::Mat crop_mask;
    cv::resize(content_mask, crop_mask, source.size(), 0.0, 0.0, cv::INTER_NEAREST);
    cv::Mat full_mask;
    if (options.crop) {
        full_mask = cv::Mat::zeros(rgb.size(), CV_8UC1);
        crop_mask.copyTo(full_mask(crop_rect));
    } else {
        full_mask = std::move(crop_mask);
    }

    std::filesystem::path prefix = options.output_prefix;
    if (prefix.empty()) {
        prefix = std::filesystem::path(kDefaultOutputDirectory) / options.input.stem();
    }
    const std::filesystem::path mask_path = mask_path_for(prefix);
    const std::filesystem::path overlay_path = overlay_path_for(prefix);
    ensure_parent_directory(mask_path);
    ensure_parent_directory(overlay_path);

    if (!cv::imwrite(mask_path.string(), full_mask)) {
        throw std::runtime_error("failed to write mask: " + mask_path.string());
    }

    cv::Mat bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    cv::Mat highlight = bgr.clone();
    highlight.setTo(cv::Scalar(0, 0, 255), full_mask);
    cv::Mat blended;
    cv::addWeighted(bgr, 0.6, highlight, 0.4, 0.0, blended);
    if (!cv::imwrite(overlay_path.string(), blended)) {
        throw std::runtime_error("failed to write overlay: " + overlay_path.string());
    }

    const double positive_ratio =
        static_cast<double>(cv::countNonZero(full_mask)) /
        static_cast<double>(full_mask.total());
    std::cout << "mask: " << mask_path << '\n';
    std::cout << "overlay: " << overlay_path << '\n';
    std::cout << "positive: " << positive_ratio * 100.0 << "%\n";
    return 0;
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
        return run(*parsed.options);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
