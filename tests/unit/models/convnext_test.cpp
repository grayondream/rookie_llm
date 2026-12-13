#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "common/status.h"
#include "models/convnext.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::StatusCode;
using rookie::models::ConvNextBackbone;
using rookie::models::ConvNextLayer;
using rookie::models::ConvNextStage;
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

TEST(ConvNextLayerTest, ZeroPointwisePathReturnsResidual) {
    const ConvNextLayer layer = zero_layer(2);
    const Tensor input{Shape{1, 2, 1, 2}, std::vector<float>{1, 2, 3, 4}};

    const auto result = layer.forward(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value().shape(), input.shape());
    for (std::size_t index = 0; index < input.numel(); ++index) {
        EXPECT_FLOAT_EQ(result.value()[index], input[index]);
    }
}

TEST(ConvNextBackboneTest, ProducesFourFeatureMapsWithExpectedShapes) {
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
    const Tensor input{Shape{1, 3, 64, 64}};

    const auto result = backbone.forward(input);

    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_EQ(result.value()[0].shape(), (Shape{1, 4, 16, 16}));
    EXPECT_EQ(result.value()[1].shape(), (Shape{1, 8, 8, 8}));
    EXPECT_EQ(result.value()[2].shape(), (Shape{1, 16, 4, 4}));
    EXPECT_EQ(result.value()[3].shape(), (Shape{1, 32, 2, 2}));
}

TEST(ConvNextBackboneTest, RejectsInputNotDivisibleByThirtyTwo) {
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
    const Tensor input{Shape{1, 3, 62, 64}};

    const auto result = backbone.forward(input);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::ShapeMismatch);
}

}
