#include <gtest/gtest.h>

#ifdef ROOKIE_WITH_LIBTORCH

#include <vector>

#include "ops/matmul.h"
#include "tensor/tensor.h"

#include <torch/torch.h>

namespace {

using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(MatmulLibTorchTest, MatchesTorchMm) {
    torch::manual_seed(1234);
    const torch::Tensor lhs_torch = torch::randn({4, 5});
    const torch::Tensor rhs_torch = torch::randn({5, 3});

    const std::vector<float> lhs_data(lhs_torch.data_ptr<float>(),
                                      lhs_torch.data_ptr<float>() + lhs_torch.numel());
    const std::vector<float> rhs_data(rhs_torch.data_ptr<float>(),
                                      rhs_torch.data_ptr<float>() + rhs_torch.numel());

    const Tensor lhs{Shape{4, 5}, lhs_data};
    const Tensor rhs{Shape{5, 3}, rhs_data};

    const auto result = rookie::ops::matmul(lhs, rhs);
    ASSERT_TRUE(result.ok());

    Tensor product = result.value();
    const torch::Tensor actual = torch::from_blob(product.data_ptr(), {4, 3}, torch::kFloat32);
    const torch::Tensor expected = torch::mm(lhs_torch, rhs_torch);

    EXPECT_TRUE(torch::allclose(actual, expected, 1e-4, 1e-5));
}

}

#endif
