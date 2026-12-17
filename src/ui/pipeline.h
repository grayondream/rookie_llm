#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "common/result.h"
#include "common/status.h"
#include "ui/graph.h"

namespace rookie::ui {

struct WriteTarget {
    NodeId node{};
    std::string output_prefix;
};

struct PipelinePlan {
    std::string input_path;
    bool has_resize{false};
    int width{0};
    int height{0};
    NodeId resize_node{};
    NodeId model_node{};
    std::string model_type;
    std::string model_path;
    float threshold{0.5F};
    std::vector<NodeId> preview_nodes;
    std::vector<WriteTarget> write_targets;
};

struct InferenceRequest {
    std::string input_path;
    std::string model_type;
    std::string model_path;
    int width{0};
    int height{0};
    float threshold{0.5F};
    std::filesystem::path cache_prefix;
};

[[nodiscard]] common::Result<PipelinePlan> plan_pipeline(const NodeGraph& graph);

[[nodiscard]] common::Result<InferenceRequest> build_inference_request(
    const PipelinePlan& plan, const std::filesystem::path& cache_prefix);

[[nodiscard]] std::string resolve_output_prefix(const PipelinePlan& plan,
                                                const std::string& configured_prefix);

[[nodiscard]] common::Status copy_inference_outputs(
    const std::filesystem::path& cache_prefix,
    const std::vector<std::string>& output_prefixes);

}
