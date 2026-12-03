#include <gtest/gtest.h>

#include <array>
#include <string_view>

#include "common/enum_name.h"

namespace {

enum class Sample {
    Alpha,
    Beta,
    Gamma,
};

using rookie::common::enum_name;
using rookie::common::kEnumCount;
using rookie::common::kEnumNames;
using rookie::common::parse_enum;

TEST(EnumNameTest, CountIsDetectedFromEnumerators) {
    EXPECT_EQ(kEnumCount<Sample>, 3U);
}

TEST(EnumNameTest, NamesAreInDeclarationOrder) {
    EXPECT_EQ(kEnumNames<Sample>[0], "Alpha");
    EXPECT_EQ(kEnumNames<Sample>[1], "Beta");
    EXPECT_EQ(kEnumNames<Sample>[2], "Gamma");
}

TEST(EnumNameTest, ValueMapsToUnqualifiedName) {
    EXPECT_EQ(enum_name(Sample::Alpha), "Alpha");
    EXPECT_EQ(enum_name(Sample::Beta), "Beta");
    EXPECT_EQ(enum_name(Sample::Gamma), "Gamma");
}

TEST(EnumNameTest, InvalidValueHasEmptyName) {
    EXPECT_TRUE(enum_name(static_cast<Sample>(99)).empty());
    EXPECT_TRUE(enum_name(static_cast<Sample>(-1)).empty());
}

TEST(EnumNameTest, ParseRoundTripsKnownNames) {
    Sample value = Sample::Alpha;

    EXPECT_TRUE(parse_enum("Beta", value));
    EXPECT_EQ(value, Sample::Beta);

    EXPECT_FALSE(parse_enum("Delta", value));
    EXPECT_EQ(value, Sample::Beta);
}

}
