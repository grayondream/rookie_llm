#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/conv2d.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::Conv2dParams;
using rookie::ops::conv2d;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(Conv2dLibTorchTest, MatchesPyTorchConv2d) {
    torch::manual_seed(2026);
    const torch::Tensor input = torch::randn({2, 3, 7, 7});
    const torch::Tensor weight = torch::randn({4, 3, 3, 3});
    const torch::Tensor bias = torch::randn({4});
    const Conv2dParams params{.stride_h = 2, .stride_w = 1, .pad_h = 1, .pad_w = 2};

    const auto result = conv2d(from_torch(input), from_torch(weight), from_torch(bias), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::conv2d(input, weight, bias, {2, 1}, {1, 2});
    expect_torch_close(to_torch(result.value()), expected);
}

TEST(Conv2dLibTorchTest, MatchesPyTorchGroupedConv2d) {
    torch::manual_seed(2027);
    const torch::Tensor input = torch::randn({1, 4, 5, 5});
    const torch::Tensor weight = torch::randn({6, 2, 3, 3});
    const torch::Tensor bias = torch::randn({6});
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1,
                              .groups = 2};

    const auto result = conv2d(from_torch(input), from_torch(weight), from_torch(bias), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected =
        torch::conv2d(input, weight, bias, {1, 1}, {1, 1}, {1, 1}, 2);
    expect_torch_close(to_torch(result.value()), expected);
}

TEST(Conv2dLibTorchTest, MatchesPyTorchDepthwiseConv2d) {
    torch::manual_seed(2028);
    const torch::Tensor input = torch::randn({1, 3, 4, 4});
    const torch::Tensor weight = torch::randn({3, 1, 3, 3});
    const torch::Tensor bias = torch::randn({3});
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1,
                              .groups = 3};

    const auto result = conv2d(from_torch(input), from_torch(weight), from_torch(bias), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected =
        torch::conv2d(input, weight, bias, {1, 1}, {1, 1}, {1, 1}, 3);
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
