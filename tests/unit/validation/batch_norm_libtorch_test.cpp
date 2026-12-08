#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/batch_norm.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::BatchNormParams;
using rookie::ops::batch_norm;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(BatchNormLibTorchTest, MatchesPyTorchFormula) {
    torch::manual_seed(2026);
    const torch::Tensor input = torch::randn({2, 3, 4, 5});
    const torch::Tensor weight = torch::randn({3});
    const torch::Tensor bias = torch::randn({3});
    const torch::Tensor running_mean = torch::randn({3});
    const torch::Tensor running_var = torch::rand({3}) + 0.5F;

    const auto result =
        batch_norm(from_torch(input), from_torch(weight), from_torch(bias),
                   from_torch(running_mean), from_torch(running_var), BatchNormParams{1e-5F});
    ASSERT_TRUE(result.ok()) << result.status().message;

    const torch::Tensor expected =
        (input - running_mean.view({1, -1, 1, 1})) /
            torch::sqrt(running_var.view({1, -1, 1, 1}) + 1e-5F) *
            weight.view({1, -1, 1, 1}) +
        bias.view({1, -1, 1, 1});
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
