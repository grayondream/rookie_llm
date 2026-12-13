#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/layer_norm.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::LayerNormParams;
using rookie::ops::layer_norm;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(LayerNormLibTorchTest, MatchesPyTorchLayerNormChannelsLast) {
    torch::manual_seed(2029);
    const torch::Tensor input = torch::randn({2, 3, 2, 2});
    const torch::Tensor weight = torch::randn({3});
    const torch::Tensor bias = torch::randn({3});
    const LayerNormParams params{.eps = 1e-6F};

    const auto result = layer_norm(from_torch(input), from_torch(weight), from_torch(bias),
                                   params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected =
        torch::layer_norm(input.permute({0, 2, 3, 1}), {3}, weight, bias, params.eps)
            .permute({0, 3, 1, 2});
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
