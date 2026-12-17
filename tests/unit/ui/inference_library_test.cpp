#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

#include "common/status.h"
#include "ui/inference_library.h"

namespace {

using rookie::common::StatusCode;
using rookie::ui::InferenceRequest;
using rookie::ui::last_non_empty_line;
using rookie::ui::resolve_inference_library_path;
using rookie::ui::run_inference_library;

TEST(InferenceLibraryTest, ExtractsLastNonEmptyLine) {
    EXPECT_EQ(last_non_empty_line("first\nsecond\r\n\n"), "second");
    EXPECT_EQ(last_non_empty_line("   \n\t"), "");
    EXPECT_EQ(last_non_empty_line("single"), "single");
}

TEST(InferenceLibraryTest, RejectsMissingLibrary) {
    const auto result = run_inference_library(
        "/definitely/not/a/real/librookie_infer.so", InferenceRequest{});
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::NotFound);
    EXPECT_NE(result.status().message.find("librookie_infer.so"), std::string::npos);
}

TEST(InferenceLibraryTest, UsesEnvironmentOverrideForLibraryPath) {
    const char* previous = std::getenv("ROOKIE_INFER_LIB");
    const std::string saved = previous != nullptr ? previous : "";
    ASSERT_EQ(setenv("ROOKIE_INFER_LIB", "/tmp/custom_rookie_infer.so", 1), 0);
    EXPECT_EQ(resolve_inference_library_path(),
              std::filesystem::path("/tmp/custom_rookie_infer.so"));
    if (previous != nullptr) {
        ASSERT_EQ(setenv("ROOKIE_INFER_LIB", saved.c_str(), 1), 0);
    } else {
        ASSERT_EQ(unsetenv("ROOKIE_INFER_LIB"), 0);
    }
}

TEST(InferenceLibraryTest, ResolvesSiblingLibraryByDefault) {
    const char* previous = std::getenv("ROOKIE_INFER_LIB");
    const std::string saved = previous != nullptr ? previous : "";
    ASSERT_EQ(unsetenv("ROOKIE_INFER_LIB"), 0);
    EXPECT_EQ(resolve_inference_library_path().filename().string(),
              "librookie_infer.so");
    if (previous != nullptr) {
        ASSERT_EQ(setenv("ROOKIE_INFER_LIB", saved.c_str(), 1), 0);
    }
}
TEST(InferenceLibraryTest, LoadsBuiltLibraryAndReportsRequestErrors) {
    const std::filesystem::path library_path = resolve_inference_library_path();
    if (!std::filesystem::exists(library_path)) {
        GTEST_SKIP() << "inference library is not built";
    }
    InferenceRequest request;
    const auto result = run_inference_library(library_path, request);
    ASSERT_TRUE(result.ok()) << result.status().message;
    EXPECT_FALSE(result.value().success);
    EXPECT_NE(result.value().output.find("input path is empty"), std::string::npos);
}

}
