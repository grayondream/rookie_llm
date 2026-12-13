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
using tensor::Shape;
using tensor::Tensor;

Result<Tensor> require_tensor(const WeightFile& weights, const std::string& name) {
    const Tensor* tensor = weights.find(name);
    if (tensor == nullptr) {
        return Status::error(StatusCode::NotFound,
                             "model loader: missing weight '" + name + "'");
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

namespace {

Result<models::DoubleConv> load_carvana_double_conv(const WeightFile& weights,
                                                    const std::string& prefix) {
    const ops::Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};
    auto conv1 = load_conv_norm(weights, prefix + ".0", prefix + ".1", params);
    if (!conv1.ok()) {
        return conv1.status();
    }
    auto conv2 = load_conv_norm(weights, prefix + ".3", prefix + ".4", params);
    if (!conv2.ok()) {
        return conv2.status();
    }
    return models::DoubleConv{std::move(conv1.value()), std::move(conv2.value())};
}

Result<models::CarvanaDownBlock> load_carvana_down(const WeightFile& weights,
                                            const std::string& prefix) {
    auto conv = load_carvana_double_conv(weights, prefix + ".maxpool_conv.1.double_conv");
    if (!conv.ok()) {
        return conv.status();
    }
    return models::CarvanaDownBlock{ops::MaxPool2dParams{}, std::move(conv.value())};
}

Result<models::CarvanaUpBlock> load_carvana_up(const WeightFile& weights,
                                        const std::string& prefix) {
    auto up_weight = require_tensor(weights, prefix + ".up.weight");
    if (!up_weight.ok()) {
        return up_weight.status();
    }
    auto up_bias = require_tensor(weights, prefix + ".up.bias");
    if (!up_bias.ok()) {
        return up_bias.status();
    }
    auto conv = load_carvana_double_conv(weights, prefix + ".conv.double_conv");
    if (!conv.ok()) {
        return conv.status();
    }
    return models::CarvanaUpBlock{ops::ConvTranspose2dParams{.stride_h = 2, .stride_w = 2},
                           std::move(up_weight.value()), std::move(up_bias.value()),
                           std::move(conv.value())};
}

}

namespace {

Result<models::UPerNetConvBlock> load_upernet_conv_block(
    const WeightFile& weights, const std::string& prefix,
    ops::Conv2dParams params) {
    auto conv_weight = require_tensor(weights, prefix + ".conv.weight");
    if (!conv_weight.ok()) {
        return conv_weight.status();
    }
    Tensor conv_bias{Shape{0}};
    if (const Tensor* stored_bias = weights.find(prefix + ".conv.bias");
        stored_bias != nullptr) {
        conv_bias = *stored_bias;
    }
    auto bn_weight = require_tensor(weights, prefix + ".batch_norm.weight");
    if (!bn_weight.ok()) {
        return bn_weight.status();
    }
    auto bn_bias = require_tensor(weights, prefix + ".batch_norm.bias");
    if (!bn_bias.ok()) {
        return bn_bias.status();
    }
    auto running_mean = require_tensor(weights, prefix + ".batch_norm.running_mean");
    if (!running_mean.ok()) {
        return running_mean.status();
    }
    auto running_var = require_tensor(weights, prefix + ".batch_norm.running_var");
    if (!running_var.ok()) {
        return running_var.status();
    }
    return models::UPerNetConvBlock{std::move(conv_weight.value()),
                                    std::move(conv_bias),
                                    std::move(bn_weight.value()),
                                    std::move(bn_bias.value()),
                                    std::move(running_mean.value()),
                                    std::move(running_var.value()), params, 1e-5F};
}

Result<models::ConvNextLayer> load_upernet_convnext_layer(
    const WeightFile& weights, const std::string& prefix) {
    auto dw_weight = require_tensor(weights, prefix + ".dwconv.weight");
    if (!dw_weight.ok()) {
        return dw_weight.status();
    }
    auto dw_bias = require_tensor(weights, prefix + ".dwconv.bias");
    if (!dw_bias.ok()) {
        return dw_bias.status();
    }
    auto norm_weight = require_tensor(weights, prefix + ".layernorm.weight");
    if (!norm_weight.ok()) {
        return norm_weight.status();
    }
    auto norm_bias = require_tensor(weights, prefix + ".layernorm.bias");
    if (!norm_bias.ok()) {
        return norm_bias.status();
    }
    auto pw1_weight = require_tensor(weights, prefix + ".pwconv1.weight");
    if (!pw1_weight.ok()) {
        return pw1_weight.status();
    }
    auto pw1_bias = require_tensor(weights, prefix + ".pwconv1.bias");
    if (!pw1_bias.ok()) {
        return pw1_bias.status();
    }
    auto pw2_weight = require_tensor(weights, prefix + ".pwconv2.weight");
    if (!pw2_weight.ok()) {
        return pw2_weight.status();
    }
    auto pw2_bias = require_tensor(weights, prefix + ".pwconv2.bias");
    if (!pw2_bias.ok()) {
        return pw2_bias.status();
    }
    return models::ConvNextLayer{std::move(dw_weight.value()),
                                 std::move(dw_bias.value()),
                                 std::move(norm_weight.value()),
                                 std::move(norm_bias.value()),
                                 std::move(pw1_weight.value()),
                                 std::move(pw1_bias.value()),
                                 std::move(pw2_weight.value()),
                                 std::move(pw2_bias.value()), 1e-6F};
}

Result<models::ConvNextStage> load_upernet_convnext_stage(const WeightFile& weights,
                                                          int stage) {
    models::ConvNextStage result;
    if (stage > 0) {
        const std::string prefix =
            "backbone.encoder.stages." + std::to_string(stage) + ".downsampling_layer";
        auto norm_weight = require_tensor(weights, prefix + ".0.weight");
        if (!norm_weight.ok()) {
            return norm_weight.status();
        }
        auto norm_bias = require_tensor(weights, prefix + ".0.bias");
        if (!norm_bias.ok()) {
            return norm_bias.status();
        }
        auto conv_weight = require_tensor(weights, prefix + ".1.weight");
        if (!conv_weight.ok()) {
            return conv_weight.status();
        }
        auto conv_bias = require_tensor(weights, prefix + ".1.bias");
        if (!conv_bias.ok()) {
            return conv_bias.status();
        }
        result.downsample_norm_weight = std::move(norm_weight.value());
        result.downsample_norm_bias = std::move(norm_bias.value());
        result.downsample_conv_weight = std::move(conv_weight.value());
        result.downsample_conv_bias = std::move(conv_bias.value());
        result.downsample_eps = 1e-6F;
    }

    static constexpr std::array<int, 4> kDepths{3, 3, 27, 3};
    for (int layer = 0; layer < kDepths[static_cast<std::size_t>(stage)]; ++layer) {
        const std::string prefix = "backbone.encoder.stages." + std::to_string(stage) +
                                   ".layers." + std::to_string(layer);
        auto loaded = load_upernet_convnext_layer(weights, prefix);
        if (!loaded.ok()) {
            return loaded.status();
        }
        result.layers.push_back(std::move(loaded.value()));
    }
    return result;
}

}

common::Result<models::CarvanaUnet> load_carvana_unet(const std::string& weight_path) {
    auto weights = WeightFile::load(weight_path);
    if (!weights.ok()) {
        return weights.status();
    }

    auto inc = load_carvana_double_conv(weights.value(), "inc.double_conv");
    if (!inc.ok()) {
        return inc.status();
    }
    auto down1 = load_carvana_down(weights.value(), "down1");
    if (!down1.ok()) {
        return down1.status();
    }
    auto down2 = load_carvana_down(weights.value(), "down2");
    if (!down2.ok()) {
        return down2.status();
    }
    auto down3 = load_carvana_down(weights.value(), "down3");
    if (!down3.ok()) {
        return down3.status();
    }
    auto down4 = load_carvana_down(weights.value(), "down4");
    if (!down4.ok()) {
        return down4.status();
    }
    auto up1 = load_carvana_up(weights.value(), "up1");
    if (!up1.ok()) {
        return up1.status();
    }
    auto up2 = load_carvana_up(weights.value(), "up2");
    if (!up2.ok()) {
        return up2.status();
    }
    auto up3 = load_carvana_up(weights.value(), "up3");
    if (!up3.ok()) {
        return up3.status();
    }
    auto up4 = load_carvana_up(weights.value(), "up4");
    if (!up4.ok()) {
        return up4.status();
    }

    auto out_weight = require_tensor(weights.value(), "outc.conv.weight");
    if (!out_weight.ok()) {
        return out_weight.status();
    }
    auto out_bias = require_tensor(weights.value(), "outc.conv.bias");
    if (!out_bias.ok()) {
        return out_bias.status();
    }
    const ops::Conv2dParams out_params{.stride_h = 1, .stride_w = 1, .pad_h = 0,
                                       .pad_w = 0};
    return models::CarvanaUnet{
        std::move(inc.value()),      std::move(down1.value()), std::move(down2.value()),
        std::move(down3.value()),    std::move(down4.value()), std::move(up1.value()),
        std::move(up2.value()),      std::move(up3.value()),   std::move(up4.value()),
        std::move(out_weight.value()), std::move(out_bias.value()), out_params};
}

common::Result<models::UPerNet> load_upernet(const std::string& weight_path) {
    auto weights = WeightFile::load(weight_path);
    if (!weights.ok()) {
        return weights.status();
    }

    auto patch_weight =
        require_tensor(weights.value(), "backbone.embeddings.patch_embeddings.weight");
    if (!patch_weight.ok()) {
        return patch_weight.status();
    }
    auto patch_bias =
        require_tensor(weights.value(), "backbone.embeddings.patch_embeddings.bias");
    if (!patch_bias.ok()) {
        return patch_bias.status();
    }
    auto patch_norm_weight =
        require_tensor(weights.value(), "backbone.embeddings.layernorm.weight");
    if (!patch_norm_weight.ok()) {
        return patch_norm_weight.status();
    }
    auto patch_norm_bias =
        require_tensor(weights.value(), "backbone.embeddings.layernorm.bias");
    if (!patch_norm_bias.ok()) {
        return patch_norm_bias.status();
    }

    models::ConvNextBackbone backbone{
        std::move(patch_weight.value()), std::move(patch_bias.value()),
        std::move(patch_norm_weight.value()), std::move(patch_norm_bias.value()), 1e-6F};
    for (int stage = 0; stage < 4; ++stage) {
        auto loaded = load_upernet_convnext_stage(weights.value(), stage);
        if (!loaded.ok()) {
            return loaded.status();
        }
        backbone.stages.push_back(std::move(loaded.value()));
    }
    for (int stage = 1; stage <= 4; ++stage) {
        const std::string prefix =
            "backbone.hidden_states_norms.stage" + std::to_string(stage);
        auto norm_weight = require_tensor(weights.value(), prefix + ".weight");
        if (!norm_weight.ok()) {
            return norm_weight.status();
        }
        auto norm_bias = require_tensor(weights.value(), prefix + ".bias");
        if (!norm_bias.ok()) {
            return norm_bias.status();
        }
        backbone.output_norm_weight.push_back(std::move(norm_weight.value()));
        backbone.output_norm_bias.push_back(std::move(norm_bias.value()));
        backbone.output_norm_eps.push_back(1e-6F);
    }

    const ops::Conv2dParams pointwise{.stride_h = 1, .stride_w = 1, .pad_h = 0,
                                      .pad_w = 0};
    const ops::Conv2dParams threed{.stride_h = 1, .stride_w = 1, .pad_h = 1,
                                   .pad_w = 1};

    std::vector<models::UPerNetPyramidPoolingBlock> psp_blocks;
    static constexpr std::array<std::int64_t, 4> kPoolScales{1, 2, 3, 6};
    for (int index = 0; index < 4; ++index) {
        const std::string prefix =
            "decode_head.psp_modules." + std::to_string(index) + ".1";
        auto block = load_upernet_conv_block(weights.value(), prefix, pointwise);
        if (!block.ok()) {
            return block.status();
        }
        psp_blocks.push_back(models::UPerNetPyramidPoolingBlock{
            kPoolScales[static_cast<std::size_t>(index)], std::move(block.value())});
    }

    auto bottleneck = load_upernet_conv_block(weights.value(), "decode_head.bottleneck",
                                              threed);
    if (!bottleneck.ok()) {
        return bottleneck.status();
    }

    std::vector<models::UPerNetConvBlock> lateral_convs;
    std::vector<models::UPerNetConvBlock> fpn_convs;
    for (int index = 0; index < 3; ++index) {
        const std::string lateral_prefix =
            "decode_head.lateral_convs." + std::to_string(index);
        auto lateral = load_upernet_conv_block(weights.value(), lateral_prefix, pointwise);
        if (!lateral.ok()) {
            return lateral.status();
        }
        lateral_convs.push_back(std::move(lateral.value()));

        const std::string fpn_prefix = "decode_head.fpn_convs." + std::to_string(index);
        auto fpn = load_upernet_conv_block(weights.value(), fpn_prefix, threed);
        if (!fpn.ok()) {
            return fpn.status();
        }
        fpn_convs.push_back(std::move(fpn.value()));
    }

    auto fpn_bottleneck =
        load_upernet_conv_block(weights.value(), "decode_head.fpn_bottleneck", threed);
    if (!fpn_bottleneck.ok()) {
        return fpn_bottleneck.status();
    }
    auto classifier_weight =
        require_tensor(weights.value(), "decode_head.classifier.weight");
    if (!classifier_weight.ok()) {
        return classifier_weight.status();
    }
    if (classifier_weight.value().rank() != 4 ||
        classifier_weight.value().dim(0) != 150 ||
        classifier_weight.value().dim(1) != 512 ||
        classifier_weight.value().dim(2) != 1 ||
        classifier_weight.value().dim(3) != 1) {
        return Status::error(StatusCode::ShapeMismatch,
                             "upernet loader: classifier weight must be [150, 512, 1, 1]");
    }
    auto classifier_bias = require_tensor(weights.value(), "decode_head.classifier.bias");
    if (!classifier_bias.ok()) {
        return classifier_bias.status();
    }
    if (classifier_bias.value().rank() != 1 ||
        classifier_bias.value().dim(0) != 150) {
        return Status::error(StatusCode::ShapeMismatch,
                             "upernet loader: classifier bias must be [150]");
    }

    models::UPerNetHead head{
        512,
        150,
        std::vector<std::int64_t>{128, 256, 512, 1024},
        std::move(psp_blocks),
        std::move(bottleneck.value()),
        std::move(lateral_convs),
        std::move(fpn_convs),
        std::move(fpn_bottleneck.value()),
        std::move(classifier_weight.value()),
        std::move(classifier_bias.value()),
    };
    return models::UPerNet{std::move(backbone), std::move(head)};
}

}
