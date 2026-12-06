#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/pooling.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::MaxPool2dParams;
using rookie::ops::max_pool2d;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(MaxPool2dLibTorchTest, MatchesPyTorchMaxPool2d) {
    torch::manual_seed(2027);
    const torch::Tensor input = torch::randn({2, 3, 8, 8});
    const MaxPool2dParams params{
        .kernel_h = 3, .kernel_w = 3, .stride_h = 2, .stride_w = 2, .pad_h = 1, .pad_w = 1};

    const auto result = max_pool2d(from_torch(input), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::max_pool2d(input, {3, 3}, {2, 2}, {1, 1});
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
