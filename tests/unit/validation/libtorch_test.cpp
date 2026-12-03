#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <torch/torch.h>
#include <string>

TEST(LibTorchTest, CpuMatMulProducesExpectedValues) {
    const torch::Tensor lhs = torch::ones({2, 3});
    const torch::Tensor rhs = torch::ones({3, 2});

    const torch::Tensor result = torch::mm(lhs, rhs);

    ASSERT_EQ(result.dim(), 2);
    ASSERT_EQ(result.size(0), 2);
    ASSERT_EQ(result.size(1), 2);
    EXPECT_FLOAT_EQ(result.sum().item<float>(), 12.0F);
    EXPECT_EQ(result.device().type(), torch::kCPU);
}

TEST(LibTorchTest, VersionMacroIsAvailable) {
    EXPECT_FALSE(std::string(TORCH_VERSION).empty());
}

#endif
