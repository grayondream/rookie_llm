#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/adaptive_avg_pool.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::AdaptiveAvgPool2dParams;
using rookie::ops::adaptive_avg_pool2d;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(AdaptiveAvgPool2dLibTorchTest, MatchesPyTorchAdaptiveAveragePool) {
    torch::manual_seed(2032);
    const torch::Tensor input = torch::randn({2, 3, 16, 16});
    const AdaptiveAvgPool2dParams params{.out_h = 6, .out_w = 6};

    const auto result = adaptive_avg_pool2d(from_torch(input), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::adaptive_avg_pool2d(input, {6, 6});
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
