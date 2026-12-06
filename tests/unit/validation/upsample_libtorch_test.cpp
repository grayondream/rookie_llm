#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include <vector>

#include "ops/upsample.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::UpsampleParams;
using rookie::ops::upsample;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(UpsampleLibTorchTest, MatchesPyTorchNearestInterpolate) {
    torch::manual_seed(2028);
    const torch::Tensor input = torch::randn({2, 3, 5, 4});
    const UpsampleParams params{.scale_h = 2, .scale_w = 3};

    const auto result = upsample(from_torch(input), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected = torch::nn::functional::interpolate(
        input, torch::nn::functional::InterpolateFuncOptions()
                   .scale_factor(std::vector<double>{2.0, 3.0})
                   .mode(torch::kNearest));
    expect_torch_close(to_torch(result.value()), expected);
}

}

#endif
