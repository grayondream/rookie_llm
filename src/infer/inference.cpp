#include "infer/inference.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/result.h"
#include "common/status.h"
#include "io/image.h"
#include "io/model_loader.h"
#include "models/carvana_unet.h"
#include "models/resnet18_unet.h"
#include "models/upernet.h"
#include "tensor/shape.h"
#include "tensor/tensor.h"

namespace rookie::infer {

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
constexpr int kUPerNetCarClass = 20;

std::filesystem::path default_model_path(ModelType type) {
    switch (type) {
        case ModelType::UPerNet:
            return kDefaultUPerNetModel;
        case ModelType::Carvana:
            return kDefaultCarvanaModel;
        case ModelType::FaceOcc:
            return kDefaultFaceOccModel;
    }
    return kDefaultUPerNetModel;
}

void apply_defaults(Options& options) {
    if (options.model.empty()) {
        options.model = default_model_path(options.model_type);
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
    if (!options.normalization) {
        options.normalization = options.model_type == ModelType::Carvana
                                    ? Normalization::None
                                    : Normalization::ImageNet;
    }
}

std::filesystem::path mask_path_for(const std::filesystem::path& prefix) {
    return std::filesystem::path(prefix.string() + "_mask.png");
}

std::filesystem::path overlay_path_for(const std::filesystem::path& prefix) {
    return std::filesystem::path(prefix.string() + "_overlay.png");
}

common::Result<cv::Mat> load_rgb(const std::filesystem::path& path) {
    const cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "failed to read image: " + path.string());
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

common::Status ensure_parent_directory(const std::filesystem::path& path) {
    const std::filesystem::path parent = path.parent_path();
    if (parent.empty()) {
        return common::Status::success();
    }
    std::error_code error;
    std::filesystem::create_directories(parent, error);
    if (error) {
        return common::Status::error(common::StatusCode::IoError,
                                     "failed to create output directory " +
                                         parent.string() + ": " + error.message());
    }
    return common::Status::success();
}

}

std::optional<ModelType> parse_model_type(std::string_view name) {
    if (name == "upernet") {
        return ModelType::UPerNet;
    }
    if (name == "carvana") {
        return ModelType::Carvana;
    }
    if (name == "faceocc") {
        return ModelType::FaceOcc;
    }
    return std::nullopt;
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

common::Status run_inference(const Options& requested, std::ostream& log) {
    Options options = requested;
    apply_defaults(options);
    if (options.input.empty()) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "input image path is empty");
    }
    if (options.width <= 0 || options.width % 32 != 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "width must be a positive multiple of 32");
    }
    if (options.height <= 0 || options.height % 32 != 0) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "height must be a positive multiple of 32");
    }
    if (!std::isfinite(options.threshold) || options.threshold < 0.0F ||
        options.threshold > 1.0F) {
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "threshold must be in [0, 1]");
    }
    if (!std::filesystem::exists(options.input)) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "input image does not exist: " +
                                         options.input.string());
    }
    if (!std::filesystem::exists(options.model)) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "model file does not exist: " +
                                         options.model.string());
    }

    log << "loading model: " << options.model.string() << '\n';
    std::optional<rookie::models::UPerNet> upernet_model;
    std::optional<rookie::models::CarvanaUnet> carvana_model;
    std::optional<rookie::models::Resnet18Unet> faceocc_model;
    if (options.model_type == ModelType::UPerNet) {
        auto loaded = rookie::io::load_upernet(options.model.string());
        if (!loaded.ok()) {
            return common::Status::error(
                loaded.status().code == common::StatusCode::Ok
                    ? common::StatusCode::Internal
                    : loaded.status().code,
                "failed to load model: " + loaded.status().message);
        }
        upernet_model.emplace(std::move(loaded.value()));
    } else if (options.model_type == ModelType::Carvana) {
        auto loaded = rookie::io::load_carvana_unet(options.model.string());
        if (!loaded.ok()) {
            return common::Status::error(
                loaded.status().code == common::StatusCode::Ok
                    ? common::StatusCode::Internal
                    : loaded.status().code,
                "failed to load model: " + loaded.status().message);
        }
        carvana_model.emplace(std::move(loaded.value()));
    } else {
        auto loaded = rookie::io::load_resnet18_unet(options.model.string());
        if (!loaded.ok()) {
            return common::Status::error(
                loaded.status().code == common::StatusCode::Ok
                    ? common::StatusCode::Internal
                    : loaded.status().code,
                "failed to load model: " + loaded.status().message);
        }
        faceocc_model.emplace(std::move(loaded.value()));
    }

    auto rgb_result = load_rgb(options.input);
    if (!rgb_result.ok()) {
        return rgb_result.status();
    }
    const cv::Mat rgb = rgb_result.value();
    cv::Mat source = rgb;
    cv::Rect crop_rect{0, 0, rgb.cols, rgb.rows};
    if (options.crop) {
        const Crop& crop = *options.crop;
        if (crop.x < 0 || crop.y < 0 || crop.width <= 0 || crop.height <= 0 ||
            crop.x + crop.width > rgb.cols || crop.y + crop.height > rgb.rows) {
            return common::Status::error(common::StatusCode::InvalidArgument,
                                         "crop rectangle is outside the image");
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
        return common::Status::error(common::StatusCode::InvalidArgument,
                                     "failed to preprocess image: " +
                                         input_tensor.status().message);
    }

    log << "running " << model_type_name(options.model_type) << " on "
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
        return common::Status::error(forward.status().code, "model forward failed: " +
                                                               forward.status().message);
    }

    const rookie::tensor::Tensor& logits = forward.value();
    const int output_channels = options.model_type == ModelType::UPerNet
                                    ? 150
                                    : (options.model_type == ModelType::Carvana ? 2 : 1);
    const rookie::tensor::Shape expected_shape{1, output_channels, options.height,
                                               options.width};
    if (logits.shape() != expected_shape) {
        return common::Status::error(common::StatusCode::ShapeMismatch,
                                     "unexpected model output shape");
    }

    std::optional<std::vector<std::uint8_t>> mask_values;
    if (options.model_type == ModelType::UPerNet) {
        auto mask = rookie::io::logits_to_class_mask(logits, kUPerNetCarClass,
                                                     options.threshold);
        if (!mask.ok()) {
            return common::Status::error(common::StatusCode::Internal,
                                         "failed to postprocess logits: " +
                                             mask.status().message);
        }
        mask_values.emplace(std::move(mask.value()));
    } else if (options.model_type == ModelType::Carvana) {
        auto mask = rookie::io::logits_to_binary_mask(logits, 1, options.threshold);
        if (!mask.ok()) {
            return common::Status::error(common::StatusCode::Internal,
                                         "failed to postprocess logits: " +
                                             mask.status().message);
        }
        mask_values.emplace(std::move(mask.value()));
    } else {
        auto mask = rookie::io::logits_to_mask(logits, options.threshold);
        if (!mask.ok()) {
            return common::Status::error(common::StatusCode::Internal,
                                         "failed to postprocess logits: " +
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
    const auto mask_parent = ensure_parent_directory(mask_path);
    if (!mask_parent.ok()) {
        return mask_parent;
    }
    const auto overlay_parent = ensure_parent_directory(overlay_path);
    if (!overlay_parent.ok()) {
        return overlay_parent;
    }

    if (!cv::imwrite(mask_path.string(), full_mask)) {
        return common::Status::error(common::StatusCode::IoError,
                                     "failed to write mask: " + mask_path.string());
    }

    cv::Mat bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    cv::Mat highlight = bgr.clone();
    highlight.setTo(cv::Scalar(0, 0, 255), full_mask);
    cv::Mat blended;
    cv::addWeighted(bgr, 0.6, highlight, 0.4, 0.0, blended);
    if (!cv::imwrite(overlay_path.string(), blended)) {
        return common::Status::error(common::StatusCode::IoError,
                                     "failed to write overlay: " + overlay_path.string());
    }

    const double positive_ratio =
        static_cast<double>(cv::countNonZero(full_mask)) /
        static_cast<double>(full_mask.total());
    log << "mask: " << mask_path.string() << '\n';
    log << "overlay: " << overlay_path.string() << '\n';
    log << "positive: " << positive_ratio * 100.0 << "%\n";
    return common::Status::success();
}

}
