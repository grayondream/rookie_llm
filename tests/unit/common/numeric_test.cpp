#include <gtest/gtest.h>

#include <limits>

#include "common/numeric.h"

namespace {

using rookie::common::clamp;
using rookie::common::nearly_equal;

TEST(NumericTest, ClampKeepsValueInsideRange) {
    EXPECT_EQ(clamp(5, 0, 10), 5);
    EXPECT_EQ(clamp(-1, 0, 10), 0);
    EXPECT_EQ(clamp(11, 0, 10), 10);
    EXPECT_EQ(clamp(0, 0, 10), 0);
    EXPECT_EQ(clamp(10, 0, 10), 10);
}

TEST(NumericTest, ClampWorksForFloatingPoint) {
    EXPECT_FLOAT_EQ(clamp(1.5F, 0.0F, 1.0F), 1.0F);
    EXPECT_FLOAT_EQ(clamp(-0.5F, 0.0F, 1.0F), 0.0F);
}

TEST(NumericTest, NearlyEqualAcceptsExactValues) {
    EXPECT_TRUE(nearly_equal(1.0F, 1.0F, 0.0F, 0.0F));
    EXPECT_TRUE(nearly_equal(-3.5, -3.5, 0.0, 0.0));
}

TEST(NumericTest, NearlyEqualUsesAbsoluteTolerance) {
    EXPECT_TRUE(nearly_equal(1.0F, 1.00005F, 1e-4F, 0.0F));
    EXPECT_FALSE(nearly_equal(1.0F, 1.01F, 1e-4F, 0.0F));
}

TEST(NumericTest, NearlyEqualUsesRelativeTolerance) {
    EXPECT_TRUE(nearly_equal(1000.0F, 1000.5F, 0.0F, 1e-3F));
    EXPECT_FALSE(nearly_equal(1000.0F, 1002.0F, 0.0F, 1e-3F));
}

TEST(NumericTest, NearlyEqualRejectsNaNAndMixedInfinity) {
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<float>::infinity();

    EXPECT_FALSE(nearly_equal(nan, nan, 1e-4F, 1e-4F));
    EXPECT_TRUE(nearly_equal(inf, inf, 0.0F, 0.0F));
    EXPECT_FALSE(nearly_equal(inf, -inf, 1e-4F, 1e-4F));
}

}
