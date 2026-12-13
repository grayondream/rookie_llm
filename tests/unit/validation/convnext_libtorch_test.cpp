#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "models/convnext.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::models::ConvNextLayer;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(ConvNextLayerLibTorchTest, MatchesManualPyTorchComposition) {
    torch::manual_seed(2033);
    constexpr std::int64_t channels = 4;
    const torch::Tensor input = torch::randn({1, channels, 3, 3});
    const torch::Tensor dw_weight = torch::randn({channels, 1, 7, 7});
    const torch::Tensor dw_bias = torch::randn({channels});
    const torch::Tensor norm_weight = torch::randn({channels});
    const torch::Tensor norm_bias = torch::randn({channels});
    const torch::Tensor pw1_weight = torch::randn({4 * channels, channels, 1, 1});
    const torch::Tensor pw1_bias = torch::randn({4 * channels});
    const torch::Tensor pw2_weight = torch::randn({channels, 4 * channels, 1, 1});
    const torch::Tensor pw2_bias = torch::randn({channels});

    const ConvNextLayer layer{
        .dw_weight = from_torch(dw_weight),
        .dw_bias = from_torch(dw_bias),
        .norm_weight = from_torch(norm_weight),
        .norm_bias = from_torch(norm_bias),
        .pw1_weight = from_torch(pw1_weight),
        .pw1_bias = from_torch(pw1_bias),
        .pw2_weight = from_torch(pw2_weight),
        .pw2_bias = from_torch(pw2_bias),
        .norm_eps = 1e-6F,
    };

    const auto result = layer.forward(from_torch(input));
    ASSERT_TRUE(result.ok()) << result.status().message;

    const torch::Tensor dw =
        torch::conv2d(input, dw_weight, dw_bias, {1, 1}, {3, 3}, {1, 1}, channels);
    const torch::Tensor normalized =
        torch::layer_norm(dw.permute({0, 2, 3, 1}), {channels}, norm_weight, norm_bias,
                          1e-6)
            .permute({0, 3, 1, 2});
    const torch::Tensor pw1 = torch::conv2d(normalized, pw1_weight, pw1_bias);
    const torch::Tensor activated = torch::gelu(pw1);
    const torch::Tensor pw2 = torch::conv2d(activated, pw2_weight, pw2_bias);
    const torch::Tensor expected = input + pw2;

    expect_torch_close(to_torch(result.value()), expected, 1e-4, 1e-5);
}

}

#endif
