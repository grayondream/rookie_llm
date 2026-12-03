#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "common/status.h"

namespace {

using rookie::common::Status;
using rookie::common::StatusCode;
using rookie::common::to_string;

TEST(StatusTest, DefaultStatusIsOk) {
    const Status status;

    EXPECT_TRUE(status.ok());
    EXPECT_EQ(status.code, StatusCode::Ok);
    EXPECT_TRUE(status.message.empty());
}

TEST(StatusTest, ErrorStatusCarriesCodeAndMessage) {
    const Status status =
        Status::error(StatusCode::ShapeMismatch, "matmul: expected [2, 3], got [2, 4]");

    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::ShapeMismatch);
    EXPECT_EQ(status.message, "matmul: expected [2, 3], got [2, 4]");
}

TEST(StatusTest, SuccessFactoryMatchesDefault) {
    const Status status = Status::success();

    EXPECT_TRUE(status.ok());
    EXPECT_EQ(status.code, StatusCode::Ok);
}

TEST(StatusTest, StatusCodeNamesAreStable) {
    EXPECT_EQ(to_string(StatusCode::Ok), "Ok");
    EXPECT_EQ(to_string(StatusCode::InvalidArgument), "InvalidArgument");
    EXPECT_EQ(to_string(StatusCode::OutOfRange), "OutOfRange");
    EXPECT_EQ(to_string(StatusCode::ShapeMismatch), "ShapeMismatch");
    EXPECT_EQ(to_string(StatusCode::Unsupported), "Unsupported");
    EXPECT_EQ(to_string(StatusCode::IoError), "IoError");
    EXPECT_EQ(to_string(StatusCode::NotFound), "NotFound");
    EXPECT_EQ(to_string(StatusCode::NotImplemented), "NotImplemented");
    EXPECT_EQ(to_string(StatusCode::Internal), "Internal");
}

}
