#include <gtest/gtest.h>

#include <vector>

#include "tensor/tensor.h"

namespace {

using rookie::tensor::DType;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

TEST(TensorTest, ConstructsZeroFilledTensor) {
    const Shape expected_shape{2, 3};
    Tensor tensor{expected_shape};

    EXPECT_EQ(tensor.shape(), expected_shape);
    EXPECT_EQ(tensor.dtype(), DType::Float32);
    EXPECT_EQ(tensor.rank(), 2U);
    EXPECT_EQ(tensor.dim(1), 3);
    EXPECT_EQ(tensor.numel(), 6U);
    EXPECT_FALSE(tensor.empty());
    EXPECT_TRUE(tensor.is_contiguous());

    const auto data = tensor.data();
    ASSERT_EQ(data.size(), 6U);
    for (const float value : data) {
        EXPECT_FLOAT_EQ(value, 0.0F);
    }
}

TEST(TensorTest, ConstructsFromOwnedData) {
    Tensor tensor{Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F}};

    EXPECT_EQ(tensor.numel(), 4U);
    EXPECT_FLOAT_EQ(tensor(0, 0), 1.0F);
    EXPECT_FLOAT_EQ(tensor(0, 1), 2.0F);
    EXPECT_FLOAT_EQ(tensor(1, 0), 3.0F);
    EXPECT_FLOAT_EQ(tensor(1, 1), 4.0F);
    EXPECT_FLOAT_EQ(tensor[3], 4.0F);
    EXPECT_FLOAT_EQ(tensor.data()[2], 3.0F);
    EXPECT_EQ(tensor.data_ptr(), tensor.data().data());
}

TEST(TensorTest, MultiIndexUsesRowMajorOrder) {
    Tensor tensor{Shape{2, 3, 2}};

    tensor(1, 2, 1) = 7.0F;

    EXPECT_FLOAT_EQ(tensor[11], 7.0F);
    EXPECT_FLOAT_EQ(tensor.data()[11], 7.0F);
}

TEST(TensorTest, StrideMatchesRowMajorLayout) {
    const Tensor tensor{Shape{2, 3, 4}};

    EXPECT_EQ(tensor.stride(0), 12U);
    EXPECT_EQ(tensor.stride(1), 4U);
    EXPECT_EQ(tensor.stride(2), 1U);
}

TEST(TensorTest, FillSetsEveryElement) {
    Tensor tensor{Shape{2, 2}};

    tensor.fill(2.5F);

    for (const float value : tensor.data()) {
        EXPECT_FLOAT_EQ(value, 2.5F);
    }
}

TEST(TensorTest, ZeroSizedDimensionProducesEmptyTensor) {
    const Tensor tensor{Shape{0, 3}};

    EXPECT_EQ(tensor.numel(), 0U);
    EXPECT_TRUE(tensor.empty());
    EXPECT_TRUE(tensor.data().empty());
    EXPECT_EQ(tensor.shape().numel(), 0);
}

TEST(TensorTest, ConstTensorExposesReadOnlyElements) {
    const Tensor tensor{Shape{1, 2}, std::vector<float>{5.0F, 6.0F}};

    EXPECT_FLOAT_EQ(tensor(0, 1), 6.0F);
    EXPECT_FLOAT_EQ(tensor[0], 5.0F);
    EXPECT_FLOAT_EQ(tensor.data()[1], 6.0F);
}

}
