#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "common/result.h"
#include "common/status.h"

namespace rookie::ui {

struct ProcessOutput {
    bool started{false};
    int exit_code{-1};
    std::string output;
};

[[nodiscard]] common::Result<ProcessOutput> run_process(
    const std::filesystem::path& executable,
    const std::vector<std::string>& arguments);

[[nodiscard]] std::string last_non_empty_line(const std::string& text);

}
