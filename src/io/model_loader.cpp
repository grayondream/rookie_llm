#include "io/model_loader.h"

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "io/weight_file.h"

namespace rookie::io {
namespace {

using common::Result;
using common::Status;
using common::StatusCode;
using tensor::Tensor;

Result<Tensor> require_tensor(const WeightFile& weights, const std::string& name) {
    const Tensor* tensor = weights.find(name);
    if (tensor == nullptr) {
        return Status::error(StatusCode::NotFound,
                             "load_resnet18_unet: missing weight '" + name + "'");
    }
    return Tensor{*tensor};
}

Result<models::ConvNorm> load_conv_norm(const WeightFile& weights,
                                        const std::string& conv_name,
                                        const std::string& bn_name,
                                        ops::Conv2dParams params) {
    auto weight = require_tensor(weights, conv_name + ".weight");
    if (!weight.ok()) {
        return weight.status();
    }
    auto bn_weight = require_tensor(weights, bn_name + ".weight");
    if (!bn_weight.ok()) {
        return bn_weight.status();
    }
    auto bn_bias = require_tensor(weights, bn_name + ".bias");
    if (!bn_bias.ok()) {
        return bn_bias.status();
    }
    auto running_mean = require_tensor(weights, bn_name + ".running_mean");
    if (!running_mean.ok()) {
        return running_mean.status();
    }
    auto running_var = require_tensor(weights, bn_name + ".running_var");
    if (!running_var.ok()) {
        return running_var.status();
    }
    return models::ConvNorm{std::move(weight.value()), std::move(bn_weight.value()),
                            std::move(bn_bias.value()), std::move(running_mean.value()),
                            std::move(running_var.value()), params, 1e-5F};
}

Result<models::BasicBlock> load_basic_block(const WeightFile& weights, int layer,
                                            int block, ops::Conv2dParams conv1_params,
                                            bool has_downsample) {
    const std::string prefix =
        "encoder.model.layer" + std::to_string(layer) + "." + std::to_string(block);
    auto conv1 = load_conv_norm(weights, prefix + ".conv1", prefix + ".bn1", conv1_params);
    if (!conv1.ok()) {
        return conv1.status();
    }
    const ops::Conv2dParams conv2_params{.stride_h = 1, .stride_w = 1, .pad_h = 1,
                                         .pad_w = 1};
    auto conv2 = load_conv_norm(weights, prefix + ".conv2", prefix + ".bn2", conv2_params);
    if (!conv2.ok()) {
        return conv2.status();
    }

    std::optional<models::ConvNorm> downsample;
    if (has_downsample) {
        const ops::Conv2dParams downsample_params{.stride_h = conv1_params.stride_h,
                                                  .stride_w = conv1_params.stride_w,
                                                  .pad_h = 0,
                                                  .pad_w = 0};
        auto loaded = load_conv_norm(weights, prefix + ".downsample.0",
                                     prefix + ".downsample.1", downsample_params);
        if (!loaded.ok()) {
            return loaded.status();
        }
        downsample.emplace(std::move(loaded.value()));
    }
    return models::BasicBlock{std::move(conv1.value()), std::move(conv2.value()),
                              std::move(downsample)};
}

Result<models::Resnet18Encoder> load_encoder(const WeightFile& weights) {
    const ops::Conv2dParams stem_params{.stride_h = 2, .stride_w = 2, .pad_h = 3,
                                        .pad_w = 3};
    auto stem = load_conv_norm(weights, "encoder.model.conv1", "encoder.model.bn1",
                               stem_params);
    if (!stem.ok()) {
        return stem.status();
    }
    const ops::MaxPool2dParams pool_params{.kernel_h = 3, .kernel_w = 3,
                                           .stride_h = 2, .stride_w = 2,
                                           .pad_h = 1, .pad_w = 1};
    std::array<std::vector<models::BasicBlock>, 4> layers;
    for (int layer = 1; layer <= 4; ++layer) {
        const bool first_layer_downsample = layer >= 2;
        for (int block = 0; block < 2; ++block) {
            const int stride = block == 0 && first_layer_downsample ? 2 : 1;
            const ops::Conv2dParams conv1_params{.stride_h = stride,
                                                 .stride_w = stride,
                                                 .pad_h = 1,
                                                 .pad_w = 1};
            auto loaded = load_basic_block(weights, layer, block, conv1_params,
                                           block == 0 && first_layer_downsample);
            if (!loaded.ok()) {
                return loaded.status();
            }
            layers[static_cast<std::size_t>(layer - 1)].push_back(
                std::move(loaded.value()));
        }
    }
    return models::Resnet18Encoder{std::move(stem.value()), pool_params,
                                   std::move(layers)};
}

Result<models::DecoderBlock> load_decoder_block(const WeightFile& weights, int index) {
    const std::string prefix = "decoder.blocks." + std::to_string(index);
    const ops::Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};
    auto conv1 =
        load_conv_norm(weights, prefix + ".conv1.0", prefix + ".conv1.1", params);
    if (!conv1.ok()) {
        return conv1.status();
    }
    auto conv2 =
        load_conv_norm(weights, prefix + ".conv2.0", prefix + ".conv2.1", params);
    if (!conv2.ok()) {
        return conv2.status();
    }
    return models::DecoderBlock{std::move(conv1.value()), std::move(conv2.value()),
                                ops::UpsampleParams{}};
}

}

common::Result<models::Resnet18Unet> load_resnet18_unet(const std::string& weight_path) {
    auto weights = WeightFile::load(weight_path);
    if (!weights.ok()) {
        return weights.status();
    }
    auto encoder = load_encoder(weights.value());
    if (!encoder.ok()) {
        return encoder.status();
    }

    std::vector<models::DecoderBlock> decoder_blocks;
    decoder_blocks.reserve(5);
    for (int index = 0; index < 5; ++index) {
        auto block = load_decoder_block(weights.value(), index);
        if (!block.ok()) {
            return block.status();
        }
        decoder_blocks.push_back(std::move(block.value()));
    }

    auto head_weight = require_tensor(weights.value(), "segmentation_head.0.weight");
    if (!head_weight.ok()) {
        return head_weight.status();
    }
    auto head_bias = require_tensor(weights.value(), "segmentation_head.0.bias");
    if (!head_bias.ok()) {
        return head_bias.status();
    }
    const ops::Conv2dParams head_params{.stride_h = 1, .stride_w = 1, .pad_h = 1,
                                        .pad_w = 1};
    return models::Resnet18Unet{std::move(encoder.value()), std::move(decoder_blocks),
                                std::move(head_weight.value()),
                                std::move(head_bias.value()), head_params};
}

}
