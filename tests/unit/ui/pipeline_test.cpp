#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/status.h"
#include "ui/graph.h"
#include "ui/pipeline.h"

namespace {

using rookie::common::StatusCode;
using rookie::ui::NodeGraph;
using rookie::ui::NodeId;
using rookie::ui::NodeType;
using rookie::ui::PipelinePlan;
using rookie::ui::build_inference_request;
using rookie::ui::copy_inference_outputs;
using rookie::ui::default_model_path;
using rookie::ui::find_nodes;
using rookie::ui::make_default_graph;
using rookie::ui::node_ids_of_type;
using rookie::ui::plan_pipeline;
using rookie::ui::resolve_output_prefix;

NodeGraph make_direct_graph() {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId model = graph.add_node(NodeType::Model);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    graph.find_node(input)->input_path = "res/imgs/car.png";
    graph.find_node(model)->model_path = "weights/model.rkweight";
    EXPECT_TRUE(graph.connect(input, 0, model, 0).ok());
    EXPECT_TRUE(graph.connect(model, 0, preview, 0).ok());
    return graph;
}

std::string read_all(const std::filesystem::path& path) {
    std::ifstream stream{path};
    return std::string{std::istreambuf_iterator<char>{stream},
                       std::istreambuf_iterator<char>{}};
}

TEST(PipelineTest, PlansDefaultGraph) {
    const NodeGraph graph = make_default_graph();
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok()) << planned.status().message;
    const PipelinePlan& plan = planned.value();
    EXPECT_EQ(plan.input_path, "res/imgs/su7ultra.png");
    EXPECT_TRUE(plan.has_resize);
    EXPECT_EQ(plan.width, 512);
    EXPECT_EQ(plan.height, 512);
    EXPECT_EQ(plan.model_type, "upernet");
    EXPECT_EQ(plan.model_path, "res/models/upernet-convnext-base/model.rkweight");
    EXPECT_FLOAT_EQ(plan.threshold, 0.5F);
    EXPECT_EQ(plan.preview_nodes.size(), 1U);
    EXPECT_EQ(plan.write_targets.size(), 1U);
    EXPECT_EQ(plan.write_targets[0].output_prefix, "");
}

TEST(PipelineTest, PlansDirectInputToModelWithoutResize) {
    const NodeGraph graph = make_direct_graph();
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok()) << planned.status().message;
    EXPECT_FALSE(planned.value().has_resize);
    EXPECT_EQ(planned.value().width, 0);
    EXPECT_EQ(planned.value().height, 0);
    EXPECT_EQ(planned.value().input_path, "res/imgs/car.png");
}

TEST(PipelineTest, RejectsMissingModelNode) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);
    graph.find_node(input)->input_path = "res/imgs/car.png";
    ASSERT_TRUE(graph.connect(input, 0, resize, 0).ok());
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::NotFound);
}

TEST(PipelineTest, RejectsMultipleModelNodes) {
    NodeGraph graph = make_direct_graph();
    graph.add_node(NodeType::Model);
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::Unsupported);
}

TEST(PipelineTest, RejectsModelWithoutInput) {
    NodeGraph graph;
    const NodeId model = graph.add_node(NodeType::Model);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    ASSERT_TRUE(graph.connect(model, 0, preview, 0).ok());
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, RejectsResizeInputNotConnectedToImageInput) {
    NodeGraph graph;
    graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);
    const NodeId model = graph.add_node(NodeType::Model);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    ASSERT_TRUE(graph.connect(resize, 0, model, 0).ok());
    ASSERT_TRUE(graph.connect(model, 0, preview, 0).ok());
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, RejectsModelWithoutOutputNode) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    graph.find_node(input)->input_path = "res/imgs/car.png";
    const NodeId model = graph.add_node(NodeType::Model);
    ASSERT_TRUE(graph.connect(input, 0, model, 0).ok());
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, RejectsInvalidResizeDimensions) {
    NodeGraph graph = make_default_graph();
    const NodeId resize = node_ids_of_type(graph, NodeType::Resize)[0];
    graph.find_node(resize)->width = 250;
    const auto planned = plan_pipeline(graph);
    EXPECT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, RejectsUnsupportedModelTypeDirectly) {
    NodeGraph graph = make_default_graph();
    const NodeId model = node_ids_of_type(graph, NodeType::Model)[0];
    graph.find_node(model)->model_type = "unknown";
    const auto planned = plan_pipeline(graph);
    ASSERT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::Unsupported);
    EXPECT_NE(planned.status().message.find("unknown"), std::string::npos);
}

TEST(PipelineTest, RejectsInvalidThreshold) {
    NodeGraph graph = make_default_graph();
    const NodeId model = node_ids_of_type(graph, NodeType::Model)[0];
    graph.find_node(model)->threshold = 1.5F;
    const auto planned = plan_pipeline(graph);
    ASSERT_FALSE(planned.ok());
    EXPECT_EQ(planned.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, BuildsInferenceRequestWithResizeAndModel) {
    NodeGraph graph = make_direct_graph();
    const NodeId input = node_ids_of_type(graph, NodeType::ImageInput)[0];
    const NodeId resize = graph.add_node(NodeType::Resize);
    graph.find_node(resize)->width = 256;
    graph.find_node(resize)->height = 128;
    const NodeId model = node_ids_of_type(graph, NodeType::Model)[0];
    ASSERT_TRUE(graph.connect(input, 0, resize, 0).ok());
    ASSERT_TRUE(graph.connect(resize, 0, model, 0).ok());
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok()) << planned.status().message;
    const auto request =
        build_inference_request(planned.value(), "/tmp/rookie_ui_cache/result");
    ASSERT_TRUE(request.ok()) << request.status().message;
    EXPECT_EQ(request.value().input_path, "res/imgs/car.png");
    EXPECT_EQ(request.value().model_type, "upernet");
    EXPECT_FLOAT_EQ(request.value().threshold, 0.5F);
    EXPECT_EQ(request.value().model_path, "weights/model.rkweight");
    EXPECT_EQ(request.value().width, 256);
    EXPECT_EQ(request.value().height, 128);
    EXPECT_EQ(request.value().cache_prefix,
              std::filesystem::path("/tmp/rookie_ui_cache/result"));
}

TEST(PipelineTest, BuildsInferenceRequestOmittingOptionalFields) {
    const NodeGraph graph = make_direct_graph();
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok());
    PipelinePlan plan = planned.value();
    plan.model_type = "carvana";
    plan.model_path.clear();
    plan.threshold = 0.25F;
    const auto request = build_inference_request(plan, "/tmp/cache_prefix");
    ASSERT_TRUE(request.ok());
    EXPECT_EQ(request.value().input_path, "res/imgs/car.png");
    EXPECT_EQ(request.value().model_type, "carvana");
    EXPECT_FLOAT_EQ(request.value().threshold, 0.25F);
    EXPECT_TRUE(request.value().model_path.empty());
    EXPECT_EQ(request.value().width, 0);
    EXPECT_EQ(request.value().height, 0);
    EXPECT_EQ(request.value().cache_prefix,
              std::filesystem::path("/tmp/cache_prefix"));
}

TEST(PipelineTest, RejectsEmptyInferenceCachePrefix) {
    const NodeGraph graph = make_direct_graph();
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok());
    const auto request = build_inference_request(planned.value(), "");
    ASSERT_FALSE(request.ok());
    EXPECT_EQ(request.status().code, StatusCode::InvalidArgument);
}

TEST(PipelineTest, ResolvesConfiguredOrDerivedOutputPrefix) {
    const NodeGraph graph = make_direct_graph();
    const auto planned = plan_pipeline(graph);
    ASSERT_TRUE(planned.ok());
    EXPECT_EQ(resolve_output_prefix(planned.value(), "custom/out"), "custom/out");
    EXPECT_EQ(resolve_output_prefix(planned.value(), ""), "res/result/car");
    EXPECT_EQ(default_model_path("upernet"),
              "res/models/upernet-convnext-base/model.rkweight");
    EXPECT_EQ(default_model_path("carvana"), "res/models/carvana/model.rkweight");
    EXPECT_EQ(default_model_path("faceocc"), "res/models/faceocc/model.rkweight");
    EXPECT_TRUE(default_model_path("unknown").empty());
}

TEST(PipelineTest, CopiesMaskAndOverlayOutputs) {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "rookie_ui_pipeline_test";
    std::error_code error;
    std::filesystem::remove_all(root, error);
    std::filesystem::create_directories(root, error);
    const std::filesystem::path cache = root / "cache_result";
    {
        std::ofstream mask{cache.string() + "_mask.png"};
        mask << "mask-bytes";
        std::ofstream overlay{cache.string() + "_overlay.png"};
        overlay << "overlay-bytes";
    }
    const std::filesystem::path first = root / "out" / "first";
    const std::filesystem::path second = root / "nested" / "deep" / "second";
    const auto status = copy_inference_outputs(
        cache, {first.string(), second.string()});
    ASSERT_TRUE(status.ok()) << status.message;
    EXPECT_EQ(read_all(first.string() + "_mask.png"), "mask-bytes");
    EXPECT_EQ(read_all(first.string() + "_overlay.png"), "overlay-bytes");
    EXPECT_EQ(read_all(second.string() + "_mask.png"), "mask-bytes");
    EXPECT_EQ(read_all(second.string() + "_overlay.png"), "overlay-bytes");
    const auto missing = copy_inference_outputs(root / "missing", {"x"});
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.code, StatusCode::NotFound);
    std::filesystem::remove_all(root, error);
}

TEST(PipelineTest, FindNodesFiltersByType) {
    const NodeGraph graph = make_default_graph();
    const auto preview = find_nodes(graph, NodeType::OutputPreview);
    ASSERT_EQ(preview.size(), 1U);
    EXPECT_EQ(preview[0]->type, NodeType::OutputPreview);
}

}
