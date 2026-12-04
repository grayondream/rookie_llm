#include <gtest/gtest.h>

#include "tensor/dtype.h"

namespace {

using rookie::tensor::DType;
using rookie::tensor::dtype_size;
using rookie::tensor::is_floating_point;
using rookie::tensor::is_integral;
using rookie::tensor::to_string;

TEST(DTypeTest, NamesComeFromEnumeratorNames) {
    EXPECT_EQ(to_string(DType::Float32), "Float32");
    EXPECT_EQ(to_string(DType::BFloat16), "BFloat16");
    EXPECT_EQ(to_string(DType::Float16), "Float16");
    EXPECT_EQ(to_string(DType::Int32), "Int32");
    EXPECT_EQ(to_string(DType::Int64), "Int64");
    EXPECT_EQ(to_string(DType::UInt8), "UInt8");
}

TEST(DTypeTest, UnknownValueFallsBackToUnknown) {
    EXPECT_EQ(to_string(static_cast<DType>(99)), "Unknown");
}

TEST(DTypeTest, SizeMatchesStorageWidth) {
    EXPECT_EQ(dtype_size(DType::Float32), 4U);
    EXPECT_EQ(dtype_size(DType::BFloat16), 2U);
    EXPECT_EQ(dtype_size(DType::Float16), 2U);
    EXPECT_EQ(dtype_size(DType::Int32), 4U);
    EXPECT_EQ(dtype_size(DType::Int64), 8U);
    EXPECT_EQ(dtype_size(DType::UInt8), 1U);
    EXPECT_EQ(dtype_size(static_cast<DType>(99)), 0U);
}

TEST(DTypeTest, ClassifiesFloatingPointAndIntegralTypes) {
    EXPECT_TRUE(is_floating_point(DType::Float32));
    EXPECT_TRUE(is_floating_point(DType::BFloat16));
    EXPECT_TRUE(is_floating_point(DType::Float16));
    EXPECT_FALSE(is_floating_point(DType::Int32));

    EXPECT_TRUE(is_integral(DType::Int32));
    EXPECT_TRUE(is_integral(DType::Int64));
    EXPECT_TRUE(is_integral(DType::UInt8));
    EXPECT_FALSE(is_integral(DType::Float32));

    EXPECT_FALSE(is_floating_point(static_cast<DType>(99)));
    EXPECT_FALSE(is_integral(static_cast<DType>(99)));
}

}
