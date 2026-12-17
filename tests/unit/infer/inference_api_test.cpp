#include <gtest/gtest.h>

#include <string>

#include "infer/rookie_infer.h"

TEST(InferenceApiTest, ExposesAbiVersion) {
    EXPECT_EQ(rookie_infer_abi_version(), ROOKIE_INFER_ABI_VERSION);
}

TEST(InferenceApiTest, RejectsNullRequest) {
    char output[256]{};
    EXPECT_NE(rookie_infer_run(nullptr, output, sizeof(output)), 0);
    EXPECT_NE(std::string(output).find("request"), std::string::npos);
}

TEST(InferenceApiTest, RejectsUnsupportedModelType) {
    RookieInferRequest request{};
    request.input_path = "res/imgs/su7ultra.png";
    request.model_type = "unknown";
    request.output_prefix = "/tmp/rookie_infer_test";
    request.width = 32;
    request.height = 32;
    request.threshold = 0.5F;
    char output[1024]{};
    EXPECT_NE(rookie_infer_run(&request, output, sizeof(output)), 0);
    EXPECT_NE(std::string(output).find("不支持的模型类型"), std::string::npos);
}

