#pragma once

#include <filesystem>
#include <string>

#include "common/result.h"
#include "common/status.h"
#include "ui/pipeline.h"

namespace rookie::ui {

struct InferenceRunOutput {
    bool success{false};
    std::string output;
};

[[nodiscard]] common::Result<InferenceRunOutput> run_inference_library(
    const std::filesystem::path& library_path, const InferenceRequest& request);

[[nodiscard]] std::filesystem::path resolve_inference_library_path();

[[nodiscard]] std::string last_non_empty_line(const std::string& text);

}
