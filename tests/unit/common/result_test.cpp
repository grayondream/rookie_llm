#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>

#include "common/result.h"
#include "common/status.h"

namespace {

using rookie::common::Result;
using rookie::common::Status;
using rookie::common::StatusCode;

TEST(ResultTest, ValueIsOkAndExposesValue) {
    Result<int> result{7};

    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value(), 7);
    EXPECT_EQ(result.status().code, StatusCode::Ok);
}

TEST(ResultTest, ValueIsMutableThroughLvalueAccess) {
    Result<std::string> result{std::string{"before"}};

    ASSERT_TRUE(result.ok());
    result.value() = "after";

    EXPECT_EQ(result.value(), "after");
}

TEST(ResultTest, ErrorExposesStatusAndIsNotOk) {
    Result<int> result{Status::error(StatusCode::InvalidArgument, "matmul: rank must be 2")};

    EXPECT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_EQ(result.status().message, "matmul: rank must be 2");
}

TEST(ResultTest, MoveOnlyValueIsSupported) {
    Result<std::unique_ptr<int>> result{std::make_unique<int>(42)};

    ASSERT_TRUE(result.ok());
    ASSERT_NE(result.value(), nullptr);
    EXPECT_EQ(*result.value(), 42);
}

TEST(ResultTest, IsMovableWhenValueIsMovable) {
    Result<std::unique_ptr<int>> result{std::make_unique<int>(9)};
    Result<std::unique_ptr<int>> moved{std::move(result)};

    ASSERT_TRUE(moved.ok());
    ASSERT_NE(moved.value(), nullptr);
    EXPECT_EQ(*moved.value(), 9);
}

TEST(ResultTest, RvalueAccessMovesValueOut) {
    Result<std::string> result{std::string{"payload"}};

    ASSERT_TRUE(result.ok());
    const std::string moved = std::move(result).value();

    EXPECT_EQ(moved, "payload");
}

}
