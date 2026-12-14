#pragma once

#include <string>
#include <unordered_map>

#include "imgui.h"
#include "ui/graph.h"

namespace rookie::ui::gui {

struct GraphPreview {
    ImTextureRef texture{};
    int width{0};
    int height{0};

    [[nodiscard]] bool valid() const {
        return width > 0 && height > 0 && texture.GetTexID() != ImTextureID_Invalid;
    }
};

struct GraphViewState {
    ImVec2 pan{0.0F, 0.0F};
    float zoom{1.0F};
    NodeId selected_node{0};
    std::unordered_map<NodeId, ImVec2> positions;
    bool dragging{false};
    NodeId drag_node{0};
    ImVec2 drag_offset{0.0F, 0.0F};
    bool panning{false};
    int pan_button{-1};
    bool linking{false};
    NodeId link_from_node{0};
    int link_from_output{0};
    std::string message;
    ImVec2 canvas_origin{0.0F, 0.0F};
    ImVec2 canvas_size{0.0F, 0.0F};
};

struct GraphViewEvents {
    bool open_model_detail{false};
    NodeId detail_node{0};
};

[[nodiscard]] ImVec2 node_size(NodeType type);

void ensure_positions(const NodeGraph& graph, GraphViewState& state);

void layout_default_graph(const NodeGraph& graph, GraphViewState& state);

void draw_graph_view(NodeGraph& graph, GraphViewState& state, const GraphPreview& preview,
                     const ImVec2& size, GraphViewEvents& events);

}
