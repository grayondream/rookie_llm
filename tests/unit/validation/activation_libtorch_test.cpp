#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/activation.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::gelu;
using rookie::ops::relu;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(ReluLibTorchTest, MatchesPyTorchRelu) {
    torch::manual_seed(2029);
    const torch::Tensor input = torch::randn({2, 3, 4, 4});

    const auto result = relu(from_torch(input));
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::relu(input);
    expect_torch_close(to_torch(result.value()), expected);
}

TEST(GeluLibTorchTest, MatchesPyTorchGelu) {
    torch::manual_seed(2030);
    const torch::Tensor input = torch::randn({2, 3, 4, 4});

    const auto result = gelu(from_torch(input));
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::gelu(input);
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
