#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common/status.h"
#include "ui/process.h"

namespace {

using rookie::common::StatusCode;
using rookie::ui::last_non_empty_line;
using rookie::ui::run_process;

TEST(ProcessTest, ExtractsLastNonEmptyLine) {
    EXPECT_EQ(last_non_empty_line("first\nsecond\r\n\n"), "second");
    EXPECT_EQ(last_non_empty_line("   \n\t"), "");
    EXPECT_EQ(last_non_empty_line("single"), "single");
}

TEST(ProcessTest, RunsCommandAndCapturesOutput) {
    const auto result = run_process("/bin/echo", {"hello", "world"});
    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_TRUE(result.value().started);
    EXPECT_EQ(result.value().exit_code, 0);
    EXPECT_NE(result.value().output.find("hello world"), std::string::npos);
}

TEST(ProcessTest, ReportsNonZeroExitCodeAndStderr) {
    const auto result =
        run_process("/bin/sh", {"-c", "echo failure-message >&2; exit 3"});
    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_TRUE(result.value().started);
    EXPECT_EQ(result.value().exit_code, 3);
    EXPECT_NE(result.value().output.find("failure-message"), std::string::npos);
}

TEST(ProcessTest, RejectsMissingExecutable) {
    const auto result = run_process("/definitely/not/a/real/executable", {});
    EXPECT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::NotFound);
}

}
