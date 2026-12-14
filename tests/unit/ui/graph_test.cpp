#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

#include "common/status.h"
#include "ui/graph.h"

namespace {

using rookie::common::StatusCode;
using rookie::ui::LinkId;
using rookie::ui::NodeGraph;
using rookie::ui::NodeId;
using rookie::ui::NodeType;
using rookie::ui::SocketKind;
using rookie::ui::connect_sockets;
using rookie::ui::make_default_graph;
using rookie::ui::node_ids_of_type;
using rookie::ui::sockets_for;

TEST(NodeGraphTest, SocketsMatchNodeTypes) {
    const auto input = sockets_for(NodeType::ImageInput);
    EXPECT_TRUE(input.inputs.empty());
    ASSERT_EQ(input.outputs.size(), 1U);
    EXPECT_EQ(input.outputs[0].kind, SocketKind::Image);

    const auto resize = sockets_for(NodeType::Resize);
    ASSERT_EQ(resize.inputs.size(), 1U);
    ASSERT_EQ(resize.outputs.size(), 1U);
    EXPECT_EQ(resize.inputs[0].kind, SocketKind::Image);
    EXPECT_EQ(resize.outputs[0].kind, SocketKind::Image);

    const auto model = sockets_for(NodeType::Model);
    ASSERT_EQ(model.inputs.size(), 1U);
    ASSERT_EQ(model.outputs.size(), 1U);
    EXPECT_EQ(model.inputs[0].kind, SocketKind::Image);
    EXPECT_EQ(model.outputs[0].kind, SocketKind::Result);

    const auto preview = sockets_for(NodeType::OutputPreview);
    ASSERT_EQ(preview.inputs.size(), 1U);
    EXPECT_EQ(preview.inputs[0].kind, SocketKind::Result);
    EXPECT_TRUE(preview.outputs.empty());

    const auto write = sockets_for(NodeType::WriteFile);
    ASSERT_EQ(write.inputs.size(), 1U);
    EXPECT_EQ(write.inputs[0].kind, SocketKind::Result);
    EXPECT_TRUE(write.outputs.empty());
}

TEST(NodeGraphTest, AddNodeAssignsIdsAndDefaults) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);
    const NodeId model = graph.add_node(NodeType::Model);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    const NodeId write = graph.add_node(NodeType::WriteFile);

    EXPECT_NE(input, resize);
    EXPECT_NE(resize, model);
    EXPECT_NE(model, preview);
    EXPECT_NE(preview, write);
    for (const NodeId id : {input, resize, model, preview, write}) {
        EXPECT_NE(id, 0);
    }
    const auto* resize_node = graph.find_node(resize);
    ASSERT_NE(resize_node, nullptr);
    EXPECT_EQ(resize_node->width, 512);
    EXPECT_EQ(resize_node->height, 512);
    const auto* model_node = graph.find_node(model);
    ASSERT_NE(model_node, nullptr);
    EXPECT_EQ(model_node->model_type, "upernet");
    EXPECT_EQ(model_node->model_path, "res/models/upernet-convnext-base/model.rkweight");
    EXPECT_FLOAT_EQ(model_node->threshold, 0.5F);
}

TEST(NodeGraphTest, ConnectsCompatibleSockets) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);

    const auto connected = graph.connect(input, 0, resize, 0);
    ASSERT_TRUE(connected.ok());
    const LinkId link_id = connected.value();
    EXPECT_NE(link_id, 0);
    ASSERT_EQ(graph.links().size(), 1U);
    const auto* incoming = graph.incoming_link(resize, 0);
    ASSERT_NE(incoming, nullptr);
    EXPECT_EQ(incoming->from_node, input);
    EXPECT_EQ(incoming->to_node, resize);
    const auto outgoing = graph.outgoing_links(input, 0);
    ASSERT_EQ(outgoing.size(), 1U);
    EXPECT_EQ(outgoing[0], link_id);
}

TEST(NodeGraphTest, RejectsSocketTypeMismatch) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId preview = graph.add_node(NodeType::OutputPreview);
    const auto result = graph.connect(input, 0, preview, 0);
    EXPECT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::InvalidArgument);
    EXPECT_TRUE(graph.links().empty());
}

TEST(NodeGraphTest, RejectsOutOfRangeSocketIndices) {
    NodeGraph graph;
    const NodeId input = graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);
    const auto bad_output = graph.connect(input, 3, resize, 0);
    EXPECT_FALSE(bad_output.ok());
    EXPECT_EQ(bad_output.status().code, StatusCode::InvalidArgument);
    const auto bad_input = graph.connect(input, 0, resize, 5);
    EXPECT_FALSE(bad_input.ok());
    EXPECT_EQ(bad_input.status().code, StatusCode::InvalidArgument);
    const auto missing = graph.connect(input, 0, 999, 0);
    EXPECT_FALSE(missing.ok());
    EXPECT_EQ(missing.status().code, StatusCode::NotFound);
}

TEST(NodeGraphTest, RejectsSelfConnectionAndCycles) {
    NodeGraph graph;
    const NodeId first = graph.add_node(NodeType::Resize);
    const NodeId second = graph.add_node(NodeType::Resize);
    EXPECT_FALSE(graph.connect(first, 0, first, 0).ok());
    ASSERT_TRUE(graph.connect(first, 0, second, 0).ok());
    const auto cycle = graph.connect(second, 0, first, 0);
    EXPECT_FALSE(cycle.ok());
    EXPECT_EQ(cycle.status().code, StatusCode::InvalidArgument);
}

TEST(NodeGraphTest, ReplacesExistingInputConnection) {
    NodeGraph graph;
    const NodeId first = graph.add_node(NodeType::ImageInput);
    const NodeId second = graph.add_node(NodeType::ImageInput);
    const NodeId resize = graph.add_node(NodeType::Resize);
    ASSERT_TRUE(graph.connect(first, 0, resize, 0).ok());
    ASSERT_TRUE(graph.connect(second, 0, resize, 0).ok());
    ASSERT_EQ(graph.links().size(), 1U);
    const auto* incoming = graph.incoming_link(resize, 0);
    ASSERT_NE(incoming, nullptr);
    EXPECT_EQ(incoming->from_node, second);
}

TEST(NodeGraphTest, RemovingNodeRemovesAttachedLinks) {
    NodeGraph graph = make_default_graph();
    const auto models = node_ids_of_type(graph, NodeType::Model);
    ASSERT_EQ(models.size(), 1U);
    const auto resizes = node_ids_of_type(graph, NodeType::Resize);
    ASSERT_EQ(resizes.size(), 1U);
    ASSERT_TRUE(graph.remove_node(models[0]).ok());
    EXPECT_EQ(node_ids_of_type(graph, NodeType::Model).size(), 0U);
    EXPECT_EQ(graph.links().size(), 1U);
    EXPECT_NE(graph.incoming_link(resizes[0], 0), nullptr);
    const auto removed = graph.remove_node(models[0]);
    EXPECT_FALSE(removed.ok());
    EXPECT_EQ(removed.code, StatusCode::NotFound);
}

TEST(NodeGraphTest, DisconnectsLinkAndInput) {
    NodeGraph graph = make_default_graph();
    const auto preview = node_ids_of_type(graph, NodeType::OutputPreview);
    ASSERT_EQ(preview.size(), 1U);
    const auto* incoming = graph.incoming_link(preview[0], 0);
    ASSERT_NE(incoming, nullptr);
    const LinkId link_id = incoming->id;
    ASSERT_TRUE(graph.disconnect(link_id).ok());
    EXPECT_EQ(graph.incoming_link(preview[0], 0), nullptr);
    EXPECT_FALSE(graph.disconnect(link_id).ok());

    const auto writes = node_ids_of_type(graph, NodeType::WriteFile);
    ASSERT_EQ(writes.size(), 1U);
    ASSERT_TRUE(graph.disconnect_input(writes[0], 0).ok());
    EXPECT_EQ(graph.incoming_link(writes[0], 0), nullptr);
    const auto again = graph.disconnect_input(writes[0], 0);
    EXPECT_FALSE(again.ok());
    EXPECT_EQ(again.code, StatusCode::NotFound);
}

TEST(NodeGraphTest, DefaultGraphMountsAllNodeTypes) {
    const NodeGraph graph = make_default_graph();
    EXPECT_EQ(node_ids_of_type(graph, NodeType::ImageInput).size(), 1U);
    EXPECT_EQ(node_ids_of_type(graph, NodeType::Resize).size(), 1U);
    EXPECT_EQ(node_ids_of_type(graph, NodeType::Model).size(), 1U);
    EXPECT_EQ(node_ids_of_type(graph, NodeType::OutputPreview).size(), 1U);
    EXPECT_EQ(node_ids_of_type(graph, NodeType::WriteFile).size(), 1U);
    ASSERT_EQ(graph.links().size(), 4U);
    const NodeId model = node_ids_of_type(graph, NodeType::Model)[0];
    EXPECT_EQ(graph.outgoing_links(model, 0).size(), 2U);
    const NodeId preview = node_ids_of_type(graph, NodeType::OutputPreview)[0];
    const NodeId write = node_ids_of_type(graph, NodeType::WriteFile)[0];
    ASSERT_NE(graph.incoming_link(preview, 0), nullptr);
    ASSERT_NE(graph.incoming_link(write, 0), nullptr);
    EXPECT_EQ(graph.incoming_link(preview, 0)->from_node, model);
    EXPECT_EQ(graph.incoming_link(write, 0)->from_node, model);
}

TEST(NodeGraphTest, ClearRemovesNodesAndLinks) {
    NodeGraph graph = make_default_graph();
    graph.clear();
    EXPECT_TRUE(graph.nodes().empty());
    EXPECT_TRUE(graph.links().empty());
    EXPECT_EQ(graph.add_node(NodeType::ImageInput), 1);
}

TEST(NodeGraphTest, ConnectSocketsReportsKindMismatch) {
    const auto status = connect_sockets(SocketKind::Image, SocketKind::Result);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code, StatusCode::InvalidArgument);
    EXPECT_TRUE(connect_sockets(SocketKind::Result, SocketKind::Result).ok());
}

}
