#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>

#include "ops/resize.h"
#include "support/libtorch_compare.h"

namespace {

using rookie::ops::ResizeBilinearParams;
using rookie::ops::resize_bilinear;
using rookie::test::expect_torch_close;
using rookie::test::from_torch;
using rookie::test::to_torch;

TEST(ResizeBilinearLibTorchTest, MatchesPyTorchAlignCornersFalse) {
    torch::manual_seed(2031);
    const torch::Tensor input = torch::randn({2, 3, 5, 7});
    const ResizeBilinearParams params{.out_h = 13, .out_w = 11};

    const auto result = resize_bilinear(from_torch(input), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected =
        torch::nn::functional::interpolate(input, torch::nn::functional::InterpolateFuncOptions()
                                                     .size(std::vector<int64_t>{13, 11})
                                                     .mode(torch::kBilinear)
                                                     .align_corners(false));
    expect_torch_close(to_torch(result.value()), expected, 1e-5F, 1e-4F);
}

TEST(ResizeBilinearLibTorchTest, MatchesPyTorchDownscale) {
    torch::manual_seed(2034);
    const torch::Tensor input = torch::randn({1, 1, 9, 9});
    const ResizeBilinearParams params{.out_h = 4, .out_w = 4};

    const auto result = resize_bilinear(from_torch(input), params);
    ASSERT_TRUE(result.ok());

    const torch::Tensor expected =
        torch::nn::functional::interpolate(input, torch::nn::functional::InterpolateFuncOptions()
                                                     .size(std::vector<int64_t>{4, 4})
                                                     .mode(torch::kBilinear)
                                                     .align_corners(false));
    expect_torch_close(to_torch(result.value()), expected, 1e-5F, 1e-4F);
}

}

#endif
