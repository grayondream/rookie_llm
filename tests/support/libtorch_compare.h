#pragma once

#ifdef ROOKIE_WITH_LIBTORCH

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "tensor/tensor.h"

namespace rookie::test {

inline torch::Tensor to_torch(const tensor::Tensor& source) {
    std::vector<std::int64_t> sizes;
    sizes.reserve(source.rank());
    for (std::size_t index = 0; index < source.rank(); ++index) {
        sizes.push_back(source.dim(index));
    }
    std::vector<float> data(source.data().begin(), source.data().end());
    return torch::from_blob(data.data(), sizes, torch::kFloat32).clone();
}

inline tensor::Tensor from_torch(const torch::Tensor& source) {
    const torch::Tensor contiguous = source.contiguous();
    std::vector<std::int64_t> sizes;
    sizes.reserve(static_cast<std::size_t>(contiguous.dim()));
    for (std::int64_t index = 0; index < contiguous.dim(); ++index) {
        sizes.push_back(contiguous.size(index));
    }
    std::vector<float> data(contiguous.data_ptr<float>(),
                            contiguous.data_ptr<float>() + contiguous.numel());
    return tensor::Tensor{tensor::Shape{std::span<const std::int64_t>{sizes}}, std::move(data)};
}

inline void expect_torch_close(const torch::Tensor& actual, const torch::Tensor& expected,
                               double rtol = 1e-4, double atol = 1e-5) {
    if (actual.dim() != expected.dim()) {
        EXPECT_EQ(actual.dim(), expected.dim());
        return;
    }
    for (std::int64_t index = 0; index < actual.dim(); ++index) {
        if (actual.size(index) != expected.size(index)) {
            EXPECT_EQ(actual.size(index), expected.size(index)) << "dim " << index;
            return;
        }
    }
    EXPECT_TRUE(torch::allclose(actual, expected, rtol, atol))
        << "max abs diff = " << (actual - expected).abs().max().item<float>();
}

}

#endif
