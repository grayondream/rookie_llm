#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <span>

#include "tensor/shape.h"

namespace {

using rookie::tensor::Shape;

TEST(ShapeTest, RankAndDimensions) {
    const Shape shape{1, 3, 224, 224};

    EXPECT_EQ(shape.rank(), 4U);
    EXPECT_EQ(shape.dim(0), 1);
    EXPECT_EQ(shape.dim(1), 3);
    EXPECT_EQ(shape.dim(2), 224);
    EXPECT_EQ(shape.dim(3), 224);
    EXPECT_EQ(shape[2], 224);
}

TEST(ShapeTest, NumelIsProductOfDimensions) {
    EXPECT_EQ(Shape({2, 3, 4}).numel(), 24);
    EXPECT_EQ(Shape({7}).numel(), 7);
    EXPECT_EQ(Shape({0, 5}).numel(), 0);
}

TEST(ShapeTest, EqualityComparesRankAndDimensions) {
    const Shape first{1, 2};
    const Shape same{1, 2};
    const Shape longer{1, 2, 1};
    const Shape different{1, 3};

    EXPECT_EQ(first, same);
    EXPECT_NE(first, longer);
    EXPECT_NE(first, different);
}

TEST(ShapeTest, ToStringUsesFixedFormat) {
    EXPECT_EQ(Shape({1, 3, 224, 224}).to_string(), "[1, 3, 224, 224]");
    EXPECT_EQ(Shape({7}).to_string(), "[7]");
}

TEST(ShapeTest, ConstructsFromSpan) {
    const std::array<std::int64_t, 3> dims{4, 5, 6};
    const Shape shape{std::span<const std::int64_t>(dims)};

    EXPECT_EQ(shape.rank(), 3U);
    EXPECT_EQ(shape.dim(0), 4);
    EXPECT_EQ(shape.dim(1), 5);
    EXPECT_EQ(shape.dim(2), 6);
}

TEST(ShapeTest, ExposesDimensionsAsSpan) {
    const Shape shape{2, 3, 4};
    const auto dims = shape.dims();

    ASSERT_EQ(dims.size(), 3U);
    EXPECT_EQ(dims[0], 2);
    EXPECT_EQ(dims[1], 3);
    EXPECT_EQ(dims[2], 4);
}

}
