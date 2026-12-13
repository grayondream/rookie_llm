#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "common/status.h"
#include "models/convnext.h"
#include "models/upernet.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::models::ConvNextBackbone;
using rookie::models::ConvNextLayer;
using rookie::models::ConvNextStage;
using rookie::models::UPerNet;
using rookie::models::UPerNetConvBlock;
using rookie::models::UPerNetHead;
using rookie::models::UPerNetPyramidPoolingBlock;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

Tensor constant(Shape shape, float value) {
    Tensor tensor{shape};
    tensor.fill(value);
    return tensor;
}

ConvNextLayer zero_layer(std::int64_t channels) {
    return ConvNextLayer{
        .dw_weight = constant(Shape{channels, 1, 7, 7}, 0.0F),
        .dw_bias = constant(Shape{channels}, 0.0F),
        .norm_weight = constant(Shape{channels}, 1.0F),
        .norm_bias = constant(Shape{channels}, 0.0F),
        .pw1_weight = constant(Shape{4 * channels, channels, 1, 1}, 0.0F),
        .pw1_bias = constant(Shape{4 * channels}, 0.0F),
        .pw2_weight = constant(Shape{channels, 4 * channels, 1, 1}, 0.0F),
        .pw2_bias = constant(Shape{channels}, 0.0F),
        .norm_eps = 1e-6F,
    };
}

ConvNextStage zero_stage(std::int64_t in_channels, std::int64_t out_channels,
                         bool downsample) {
    ConvNextStage stage;
    if (downsample) {
        stage.downsample_norm_weight = constant(Shape{in_channels}, 1.0F);
        stage.downsample_norm_bias = constant(Shape{in_channels}, 0.0F);
        stage.downsample_conv_weight =
            constant(Shape{out_channels, in_channels, 2, 2}, 0.0F);
        stage.downsample_conv_bias = constant(Shape{out_channels}, 0.0F);
    }
    stage.layers.push_back(zero_layer(out_channels));
    return stage;
}

ConvNextBackbone zero_backbone() {
    ConvNextBackbone backbone{constant(Shape{4, 3, 4, 4}, 0.0F),
                              constant(Shape{4}, 0.0F),
                              constant(Shape{4}, 1.0F),
                              constant(Shape{4}, 0.0F)};
    backbone.stages.push_back(zero_stage(4, 4, false));
    backbone.stages.push_back(zero_stage(4, 8, true));
    backbone.stages.push_back(zero_stage(8, 16, true));
    backbone.stages.push_back(zero_stage(16, 32, true));
    for (std::int64_t channels : {4, 8, 16, 32}) {
        backbone.output_norm_weight.push_back(constant(Shape{channels}, 1.0F));
        backbone.output_norm_bias.push_back(constant(Shape{channels}, 0.0F));
        backbone.output_norm_eps.push_back(1e-6F);
    }
    return backbone;
}

UPerNetConvBlock zero_block(std::int64_t in_channels, std::int64_t out_channels,
                            std::int64_t kernel, std::int64_t padding) {
    return UPerNetConvBlock{
        .conv_weight = constant(Shape{out_channels, in_channels, kernel, kernel}, 0.0F),
        .conv_bias = constant(Shape{0}, 0.0F),
        .bn_weight = constant(Shape{out_channels}, 1.0F),
        .bn_bias = constant(Shape{out_channels}, 0.0F),
        .running_mean = constant(Shape{out_channels}, 0.0F),
        .running_var = constant(Shape{out_channels}, 1.0F),
        .conv_params = {.stride_h = 1,
                        .stride_w = 1,
                        .pad_h = padding,
                        .pad_w = padding},
        .bn_eps = 1e-5F,
    };
}

UPerNetHead zero_head() {
    constexpr std::int64_t hidden = 8;
    constexpr std::int64_t classes = 3;
    const std::vector<std::int64_t> in_channels{4, 8, 16, 32};
    std::vector<UPerNetPyramidPoolingBlock> psp_blocks;
    for (const std::int64_t scale : {1, 1, 1, 1}) {
        psp_blocks.push_back(
            UPerNetPyramidPoolingBlock{.pool_scale = scale,
                                       .conv = zero_block(32, hidden, 1, 0)});
    }
    std::vector<UPerNetConvBlock> laterals;
    for (std::size_t index = 0; index < 3; ++index) {
        laterals.push_back(zero_block(in_channels[index], hidden, 1, 0));
    }
    std::vector<UPerNetConvBlock> fpn_convs;
    for (std::size_t index = 0; index < 3; ++index) {
        fpn_convs.push_back(zero_block(hidden, hidden, 3, 1));
    }
    return UPerNetHead{
        hidden,
        classes,
        in_channels,
        std::move(psp_blocks),
        zero_block(32 + 4 * hidden, hidden, 3, 1),
        std::move(laterals),
        std::move(fpn_convs),
        zero_block(4 * hidden, hidden, 3, 1),
        constant(Shape{classes, hidden, 1, 1}, 0.0F),
        constant(Shape{classes}, 0.0F),
    };
}

TEST(UPerNetTest, ProducesLogitsAtInputResolution) {
    UPerNet model{zero_backbone(), zero_head()};
    const Tensor input{Shape{1, 3, 64, 64}};

    const auto result = model.forward(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), (Shape{1, 3, 64, 64}));
    for (std::size_t index = 0; index < result.value().numel(); ++index) {
        EXPECT_FLOAT_EQ(result.value()[index], 0.0F);
    }
}

TEST(UPerNetTest, RejectsInputNotDivisibleByThirtyTwo) {
    UPerNet model{zero_backbone(), zero_head()};
    const Tensor input{Shape{1, 3, 62, 64}};

    const auto result = model.forward(input);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

}
