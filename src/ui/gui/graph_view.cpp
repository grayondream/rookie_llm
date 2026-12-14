#include "graph_view.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <vector>

namespace rookie::ui::gui {

namespace {

constexpr float kNodeWidth = 200.0F;
constexpr float kHeaderHeight = 32.0F;
constexpr float kFirstSocketY = 54.0F;
constexpr float kSocketSpacing = 24.0F;

struct SocketHit {
    bool valid{false};
    NodeId node{0};
    int index{0};
    bool output{false};
};

struct NodeScreenLayout {
    ImVec2 world_position{0.0F, 0.0F};
    ImVec2 world_size{0.0F, 0.0F};
    ImVec2 screen_min{0.0F, 0.0F};
    ImVec2 screen_max{0.0F, 0.0F};
    std::vector<ImVec2> inputs;
    std::vector<ImVec2> outputs;
};

ImU32 socket_color(SocketKind kind) {
    if (kind == SocketKind::Image) {
        return IM_COL32(86, 156, 255, 255);
    }
    return IM_COL32(83, 196, 128, 255);
}

ImU32 node_accent(NodeType type) {
    switch (type) {
        case NodeType::ImageInput:
            return IM_COL32(46, 112, 186, 255);
        case NodeType::Resize:
            return IM_COL32(40, 137, 148, 255);
        case NodeType::Model:
            return IM_COL32(126, 76, 190, 255);
        case NodeType::OutputPreview:
            return IM_COL32(55, 140, 92, 255);
        case NodeType::WriteFile:
            return IM_COL32(167, 122, 48, 255);
    }
    return IM_COL32(90, 90, 100, 255);
}

ImVec2 default_position(NodeType type) {
    switch (type) {
        case NodeType::ImageInput:
            return ImVec2(15.0F, 150.0F);
        case NodeType::Resize:
            return ImVec2(235.0F, 150.0F);
        case NodeType::Model:
            return ImVec2(455.0F, 150.0F);
        case NodeType::OutputPreview:
            return ImVec2(675.0F, 30.0F);
        case NodeType::WriteFile:
            return ImVec2(675.0F, 310.0F);
    }
    return ImVec2(100.0F, 100.0F);
}

std::string fit_text(ImFont* font, float font_size, const std::string& text,
                     float max_width) {
    if (text.empty() || max_width <= 0.0F) {
        return {};
    }
    if (font->CalcTextSizeA(font_size, FLT_MAX, 0.0F, text.c_str()).x <= max_width) {
        return text;
    }
    std::string result = text;
    while (result.size() > 1U) {
        result.pop_back();
        const std::string candidate = result + "...";
        if (font->CalcTextSizeA(font_size, FLT_MAX, 0.0F, candidate.c_str()).x <=
            max_width) {
            return candidate;
        }
    }
    return "...";
}

std::string filename_or(const std::string& path, const char* empty_label) {
    if (path.empty()) {
        return empty_label;
    }
    const std::filesystem::path value{path};
    const std::string filename = value.filename().string();
    return filename.empty() ? path : filename;
}

std::string format_threshold(float value) {
    char buffer[32]{};
    std::snprintf(buffer, sizeof(buffer), "%.2f", value);
    return buffer;
}

bool point_inside(const ImVec2& point, const ImVec2& minimum, const ImVec2& maximum) {
    return point.x >= minimum.x && point.y >= minimum.y && point.x <= maximum.x &&
           point.y <= maximum.y;
}

float distance_squared(const ImVec2& left, const ImVec2& right) {
    const float dx = left.x - right.x;
    const float dy = left.y - right.y;
    return dx * dx + dy * dy;
}

std::unordered_map<NodeId, NodeScreenLayout> build_layouts(
    const NodeGraph& graph, const GraphViewState& state, const ImVec2& origin) {
    std::unordered_map<NodeId, NodeScreenLayout> layouts;
    const ImVec2 offset{origin.x + state.pan.x, origin.y + state.pan.y};
    for (const Node& node : graph.nodes()) {
        const auto position = state.positions.find(node.id);
        const ImVec2 world_position =
            position == state.positions.end() ? default_position(node.type)
                                              : position->second;
        const ImVec2 size = node_size(node.type);
        NodeScreenLayout layout;
        layout.world_position = world_position;
        layout.world_size = size;
        layout.screen_min =
            ImVec2(offset.x + world_position.x * state.zoom,
                   offset.y + world_position.y * state.zoom);
        layout.screen_max =
            ImVec2(layout.screen_min.x + size.x * state.zoom,
                   layout.screen_min.y + size.y * state.zoom);
        const NodeSockets sockets = sockets_for(node.type);
        for (std::size_t index = 0; index < sockets.inputs.size(); ++index) {
            const ImVec2 world{world_position.x,
                               world_position.y + kFirstSocketY +
                                   static_cast<float>(index) * kSocketSpacing};
            layout.inputs.push_back(
                ImVec2(offset.x + world.x * state.zoom, offset.y + world.y * state.zoom));
        }
        for (std::size_t index = 0; index < sockets.outputs.size(); ++index) {
            const ImVec2 world{world_position.x + size.x,
                               world_position.y + kFirstSocketY +
                                   static_cast<float>(index) * kSocketSpacing};
            layout.outputs.push_back(
                ImVec2(offset.x + world.x * state.zoom, offset.y + world.y * state.zoom));
        }
        layouts.emplace(node.id, std::move(layout));
    }
    return layouts;
}

}

ImVec2 node_size(NodeType type) {
    switch (type) {
        case NodeType::ImageInput:
        case NodeType::Resize:
            return ImVec2(kNodeWidth, 108.0F);
        case NodeType::Model:
            return ImVec2(kNodeWidth, 144.0F);
        case NodeType::OutputPreview:
            return ImVec2(kNodeWidth, 236.0F);
        case NodeType::WriteFile:
            return ImVec2(kNodeWidth, 132.0F);
    }
    return ImVec2(kNodeWidth, 108.0F);
}

void ensure_positions(const NodeGraph& graph, GraphViewState& state) {
    std::unordered_set<NodeId> live_ids;
    for (const Node& node : graph.nodes()) {
        live_ids.insert(node.id);
    }
    for (auto iterator = state.positions.begin(); iterator != state.positions.end();) {
        if (live_ids.find(iterator->first) == live_ids.end()) {
            iterator = state.positions.erase(iterator);
        } else {
            ++iterator;
        }
    }
    for (const Node& node : graph.nodes()) {
        if (state.positions.find(node.id) != state.positions.end()) {
            continue;
        }
        ImVec2 position = default_position(node.type);
        int collision_index = 0;
        for (;;) {
            bool occupied = false;
            for (const auto& entry : state.positions) {
                const ImVec2& existing = entry.second;
                if (std::abs(existing.x - position.x) < 1.0F &&
                    std::abs(existing.y - position.y) < 1.0F) {
                    occupied = true;
                    break;
                }
            }
            if (!occupied) {
                break;
            }
            ++collision_index;
            position = ImVec2(default_position(node.type).x,
                              default_position(node.type).y +
                                  static_cast<float>(collision_index) * 170.0F);
        }
        state.positions.emplace(node.id, position);
    }
}

void layout_default_graph(const NodeGraph& graph, GraphViewState& state) {
    state.positions.clear();
    int input_count = 0;
    int resize_count = 0;
    int model_count = 0;
    int preview_count = 0;
    int write_count = 0;
    for (const Node& node : graph.nodes()) {
        ImVec2 position = default_position(node.type);
        switch (node.type) {
            case NodeType::ImageInput:
                position.y += static_cast<float>(input_count++) * 170.0F;
                break;
            case NodeType::Resize:
                position.y += static_cast<float>(resize_count++) * 170.0F;
                break;
            case NodeType::Model:
                position.y += static_cast<float>(model_count++) * 170.0F;
                break;
            case NodeType::OutputPreview:
                position.y += static_cast<float>(preview_count++) * 250.0F;
                break;
            case NodeType::WriteFile:
                position.y += static_cast<float>(write_count++) * 170.0F;
                break;
        }
        state.positions.emplace(node.id, position);
    }
}

void draw_graph_view(NodeGraph& graph, GraphViewState& state, const GraphPreview& preview,
                     const ImVec2& size, GraphViewEvents& events) {
    ensure_positions(graph, state);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0F, 0.0F));
    ImGui::BeginChild("##graph_canvas", size, true,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse |
                          ImGuiWindowFlags_NoMove);
    ImGui::PopStyleVar();

    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const ImVec2 canvas_size = ImGui::GetContentRegionAvail();
    state.canvas_origin = origin;
    state.canvas_size = canvas_size;
    ImGui::InvisibleButton("##graph_canvas_bg", canvas_size,
                           ImGuiButtonFlags_MouseButtonLeft |
                               ImGuiButtonFlags_MouseButtonRight |
                               ImGuiButtonFlags_MouseButtonMiddle);
    const bool canvas_hovered = ImGui::IsItemHovered();
    ImDrawList* draw_list = ImGui::GetWindowDrawList();
    draw_list->PushClipRect(origin, ImVec2(origin.x + canvas_size.x, origin.y + canvas_size.y),
                            true);

    const ImGuiIO& io = ImGui::GetIO();
    if (canvas_hovered && io.MouseWheel != 0.0F) {
        const ImVec2 mouse_relative{io.MousePos.x - origin.x, io.MousePos.y - origin.y};
        const ImVec2 world_before{
            (mouse_relative.x - state.pan.x) / state.zoom,
            (mouse_relative.y - state.pan.y) / state.zoom,
        };
        const float factor = io.MouseWheel > 0.0F ? 1.1F : 1.0F / 1.1F;
        state.zoom = std::clamp(state.zoom * factor, 0.35F, 2.0F);
        state.pan.x = mouse_relative.x - world_before.x * state.zoom;
        state.pan.y = mouse_relative.y - world_before.y * state.zoom;
    }

    std::unordered_map<NodeId, NodeScreenLayout> layouts =
        build_layouts(graph, state, origin);

    SocketHit socket_hit;
    float best_socket_distance = 14.0F * 14.0F;
    for (const Node& node : graph.nodes()) {
        const NodeScreenLayout& layout = layouts.at(node.id);
        for (std::size_t index = 0; index < layout.inputs.size(); ++index) {
            const float distance = distance_squared(io.MousePos, layout.inputs[index]);
            if (distance < best_socket_distance) {
                best_socket_distance = distance;
                socket_hit = SocketHit{true, node.id, static_cast<int>(index), false};
            }
        }
        for (std::size_t index = 0; index < layout.outputs.size(); ++index) {
            const float distance = distance_squared(io.MousePos, layout.outputs[index]);
            if (distance < best_socket_distance) {
                best_socket_distance = distance;
                socket_hit = SocketHit{true, node.id, static_cast<int>(index), true};
            }
        }
    }

    const Node* hovered_node = nullptr;
    if (state.selected_node != 0) {
        const auto selected_layout = layouts.find(state.selected_node);
        if (selected_layout != layouts.end() &&
            point_inside(io.MousePos, selected_layout->second.screen_min,
                         selected_layout->second.screen_max)) {
            hovered_node = graph.find_node(state.selected_node);
        }
    }
    if (hovered_node == nullptr) {
        for (auto iterator = graph.nodes().rbegin(); iterator != graph.nodes().rend();
             ++iterator) {
            if (iterator->id == state.selected_node) {
                continue;
            }
            const NodeScreenLayout& layout = layouts.at(iterator->id);
            if (point_inside(io.MousePos, layout.screen_min, layout.screen_max)) {
                hovered_node = &*iterator;
                break;
            }
        }
    }

    const auto world_mouse = [&]() {
        return ImVec2((io.MousePos.x - origin.x - state.pan.x) / state.zoom,
                      (io.MousePos.y - origin.y - state.pan.y) / state.zoom);
    };

    if (state.linking) {
        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
            if (socket_hit.valid && !socket_hit.output) {
                const auto status = graph.connect(state.link_from_node,
                                                  state.link_from_output, socket_hit.node,
                                                  socket_hit.index);
                if (!status.ok()) {
                    state.message = status.status().message;
                } else {
                    state.message.clear();
                    state.selected_node = socket_hit.node;
                }
            }
            state.linking = false;
        } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            state.linking = false;
        }
    } else if (state.dragging) {
        if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            const auto position = state.positions.find(state.drag_node);
            if (position != state.positions.end()) {
                const ImVec2 mouse = world_mouse();
                position->second = ImVec2(mouse.x - state.drag_offset.x,
                                          mouse.y - state.drag_offset.y);
            }
        } else {
            state.dragging = false;
        }
    } else if (state.panning) {
        if (state.pan_button >= 0 && ImGui::IsMouseDown(state.pan_button)) {
            state.pan.x += io.MouseDelta.x;
            state.pan.y += io.MouseDelta.y;
        } else {
            state.panning = false;
            state.pan_button = -1;
        }
    } else if (canvas_hovered) {
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            if (socket_hit.valid && socket_hit.output) {
                state.linking = true;
                state.link_from_node = socket_hit.node;
                state.link_from_output = socket_hit.index;
                state.selected_node = socket_hit.node;
                state.message.clear();
            } else if (hovered_node != nullptr) {
                state.selected_node = hovered_node->id;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    if (hovered_node->type == NodeType::Model) {
                        events.open_model_detail = true;
                        events.detail_node = hovered_node->id;
                    }
                } else {
                    const auto position = state.positions.find(hovered_node->id);
                    if (position != state.positions.end()) {
                        const ImVec2 mouse = world_mouse();
                        state.drag_offset = ImVec2(mouse.x - position->second.x,
                                                   mouse.y - position->second.y);
                        state.dragging = true;
                        state.drag_node = hovered_node->id;
                    }
                }
            } else {
                state.selected_node = 0;
                state.panning = true;
                state.pan_button = ImGuiMouseButton_Left;
            }
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            state.panning = true;
            state.pan_button = ImGuiMouseButton_Right;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
            state.panning = true;
            state.pan_button = ImGuiMouseButton_Middle;
        }
    }

    if (canvas_hovered && !io.WantTextInput && state.selected_node != 0 &&
        ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        const NodeId removed_id = state.selected_node;
        const auto status = graph.remove_node(removed_id);
        if (status.ok()) {
            state.selected_node = 0;
            state.positions.erase(removed_id);
            if (state.drag_node == removed_id) {
                state.dragging = false;
            }
            if (state.link_from_node == removed_id) {
                state.linking = false;
            }
        } else {
            state.message = status.message;
        }
    }

    layouts = build_layouts(graph, state, origin);

    draw_list->AddRectFilled(origin, ImVec2(origin.x + canvas_size.x, origin.y + canvas_size.y),
                             IM_COL32(21, 23, 29, 255));
    const float grid_step = 32.0F * state.zoom;
    if (grid_step >= 8.0F) {
        float x = origin.x + std::fmod(state.pan.x, grid_step);
        if (x > origin.x) {
            x -= grid_step;
        }
        for (; x < origin.x + canvas_size.x; x += grid_step) {
            draw_list->AddLine(ImVec2(x, origin.y), ImVec2(x, origin.y + canvas_size.y),
                               IM_COL32(34, 38, 47, 255));
        }
        float y = origin.y + std::fmod(state.pan.y, grid_step);
        if (y > origin.y) {
            y -= grid_step;
        }
        for (; y < origin.y + canvas_size.y; y += grid_step) {
            draw_list->AddLine(ImVec2(origin.x, y), ImVec2(origin.x + canvas_size.x, y),
                               IM_COL32(34, 38, 47, 255));
        }
    }

    const auto draw_curve = [&](const ImVec2& start, const ImVec2& end, ImU32 color,
                                float thickness) {
        const float bend = std::max(60.0F, std::abs(end.x - start.x) * 0.5F);
        draw_list->AddBezierCubic(start, ImVec2(start.x + bend, start.y),
                                  ImVec2(end.x - bend, end.y), end, color, thickness, 0);
    };

    for (const Link& link : graph.links()) {
        const Node* source = graph.find_node(link.from_node);
        const auto source_layout = layouts.find(link.from_node);
        const auto target_layout = layouts.find(link.to_node);
        if (source == nullptr || source_layout == layouts.end() ||
            target_layout == layouts.end()) {
            continue;
        }
        const NodeSockets sockets = sockets_for(source->type);
        if (link.from_output < 0 ||
            static_cast<std::size_t>(link.from_output) >= sockets.outputs.size() ||
            link.to_input < 0 ||
            static_cast<std::size_t>(link.to_input) >=
                target_layout->second.inputs.size()) {
            continue;
        }
        const ImVec2 start =
            source_layout->second.outputs[static_cast<std::size_t>(link.from_output)];
        const ImVec2 end =
            target_layout->second.inputs[static_cast<std::size_t>(link.to_input)];
        draw_curve(start, end, socket_color(sockets.outputs[static_cast<std::size_t>(
                                  link.from_output)].kind),
                   std::max(1.6F, 2.6F * state.zoom));
    }

    if (state.linking) {
        const auto source_layout = layouts.find(state.link_from_node);
        if (source_layout != layouts.end() && state.link_from_output >= 0 &&
            static_cast<std::size_t>(state.link_from_output) <
                source_layout->second.outputs.size()) {
            const ImVec2 start =
                source_layout->second.outputs[static_cast<std::size_t>(
                    state.link_from_output)];
            draw_curve(start, io.MousePos, IM_COL32(240, 196, 72, 255),
                       std::max(1.6F, 2.4F * state.zoom));
        }
    }

    ImFont* font = ImGui::GetFont();
    const float zoom = state.zoom;
    const float title_size = 15.0F * zoom;
    const float body_size = 12.5F * zoom;

    const auto draw_node = [&](const Node& node) {
        const auto layout_iterator = layouts.find(node.id);
        if (layout_iterator == layouts.end()) {
            return;
        }
        const NodeScreenLayout& layout = layout_iterator->second;
        const ImVec2 minimum = layout.screen_min;
        const ImVec2 maximum = layout.screen_max;
        const float rounding = 8.0F * zoom;
        const bool selected = node.id == state.selected_node;
        const bool hovered = hovered_node != nullptr && hovered_node->id == node.id;
        draw_list->AddRectFilled(minimum, maximum, IM_COL32(34, 38, 47, 250), rounding);
        draw_list->AddRectFilled(minimum,
                                 ImVec2(maximum.x, minimum.y + kHeaderHeight * zoom),
                                 node_accent(node.type), rounding,
                                 ImDrawFlags_RoundCornersTop);
        ImU32 border = IM_COL32(78, 86, 104, 255);
        if (hovered) {
            border = IM_COL32(142, 160, 190, 255);
        }
        if (selected) {
            border = IM_COL32(250, 200, 80, 255);
        }
        draw_list->AddRect(minimum, maximum, border, rounding, 0,
                           selected ? 2.6F : 1.2F);

        const std::string title{to_string(node.type)};
        draw_list->AddText(font, title_size,
                           ImVec2(minimum.x + 12.0F * zoom, minimum.y + 7.0F * zoom),
                           IM_COL32(245, 247, 250, 255), title.c_str());

        const auto socket_screen = [&](std::size_t index, bool output) {
            return output ? layout.outputs[index] : layout.inputs[index];
        };
        const auto draw_socket = [&](const ImVec2& center, SocketKind kind, bool output,
                                     int index) {
            const float radius = std::clamp(6.0F * zoom, 4.0F, 9.0F);
            draw_list->AddCircleFilled(center, radius, socket_color(kind));
            draw_list->AddCircle(center, radius, IM_COL32(18, 20, 25, 255), 0, 1.5F);
            if (socket_hit.valid && socket_hit.node == node.id &&
                socket_hit.output == output && socket_hit.index == index) {
                draw_list->AddCircle(center, radius + 3.0F,
                                     IM_COL32(250, 210, 90, 255), 0, 2.0F);
            }
        };

        const NodeSockets sockets = sockets_for(node.type);
        for (std::size_t index = 0; index < sockets.inputs.size(); ++index) {
            draw_socket(layout.inputs[index], sockets.inputs[index].kind, false,
                        static_cast<int>(index));
        }
        for (std::size_t index = 0; index < sockets.outputs.size(); ++index) {
            draw_socket(layout.outputs[index], sockets.outputs[index].kind, true,
                        static_cast<int>(index));
        }

        const float socket_label_size = 12.0F * zoom;
        for (std::size_t index = 0; index < sockets.inputs.size(); ++index) {
            const std::string label{sockets.inputs[index].name};
            const ImVec2 point = socket_screen(index, false);
            draw_list->AddText(font, socket_label_size,
                               ImVec2(point.x + 12.0F * zoom,
                                      point.y - socket_label_size * 0.6F),
                               IM_COL32(208, 214, 225, 255), label.c_str());
        }
        for (std::size_t index = 0; index < sockets.outputs.size(); ++index) {
            const std::string label{sockets.outputs[index].name};
            const ImVec2 point = socket_screen(index, true);
            const ImVec2 label_size =
                font->CalcTextSizeA(socket_label_size, FLT_MAX, 0.0F, label.c_str());
            draw_list->AddText(font, socket_label_size,
                               ImVec2(point.x - 12.0F * zoom - label_size.x,
                                      point.y - socket_label_size * 0.6F),
                               IM_COL32(208, 214, 225, 255), label.c_str());
        }

        const float content_max_width = (layout.world_size.x - 28.0F) * zoom;
        const auto draw_content_line = [&](float world_y, const std::string& text,
                                           ImU32 color) {
            const ImVec2 screen{origin.x + state.pan.x +
                                    (layout.world_position.x + 14.0F) * zoom,
                                origin.y + state.pan.y +
                                    (layout.world_position.y + world_y) * zoom};
            const std::string clipped =
                fit_text(font, body_size, text, content_max_width);
            draw_list->AddText(font, body_size, screen, color, clipped.c_str());
        };

        const ImU32 body_text = IM_COL32(205, 212, 224, 255);
        const ImU32 subtle_text = IM_COL32(150, 160, 178, 255);
        switch (node.type) {
            case NodeType::ImageInput:
                draw_content_line(80.0F,
                                  filename_or(node.input_path, "未选择输入文件"),
                                  body_text);
                break;
            case NodeType::Resize:
                draw_content_line(80.0F,
                                  std::to_string(node.width) + " x " +
                                      std::to_string(node.height),
                                  body_text);
                break;
            case NodeType::Model:
                draw_content_line(80.0F, node.model_type, body_text);
                draw_content_line(100.0F,
                                  "阈值 " + format_threshold(node.threshold), subtle_text);
                draw_content_line(120.0F, "双击放大（预留）", subtle_text);
                break;
            case NodeType::WriteFile:
                draw_content_line(80.0F, "输出前缀", subtle_text);
                draw_content_line(100.0F,
                                  node.output_prefix.empty()
                                      ? "默认 res/result/<输入文件名>"
                                      : node.output_prefix,
                                  body_text);
                break;
            case NodeType::OutputPreview: {
                const ImVec2 box_min{
                    origin.x + state.pan.x +
                        (layout.world_position.x + 12.0F) * zoom,
                    origin.y + state.pan.y +
                        (layout.world_position.y + 74.0F) * zoom};
                const ImVec2 box_max{
                    origin.x + state.pan.x +
                        (layout.world_position.x + layout.world_size.x - 12.0F) * zoom,
                    origin.y + state.pan.y +
                        (layout.world_position.y + layout.world_size.y - 12.0F) * zoom};
                draw_list->AddRectFilled(box_min, box_max, IM_COL32(16, 18, 23, 255),
                                         4.0F * zoom);
                if (preview.valid()) {
                    const float box_width = box_max.x - box_min.x;
                    const float box_height = box_max.y - box_min.y;
                    const float image_aspect =
                        static_cast<float>(preview.width) /
                        static_cast<float>(preview.height);
                    float draw_width = box_width;
                    float draw_height = draw_width / image_aspect;
                    if (draw_height > box_height) {
                        draw_height = box_height;
                        draw_width = draw_height * image_aspect;
                    }
                    const ImVec2 image_min{
                        box_min.x + (box_width - draw_width) * 0.5F,
                        box_min.y + (box_height - draw_height) * 0.5F};
                    const ImVec2 image_max{image_min.x + draw_width,
                                           image_min.y + draw_height};
                    draw_list->AddImage(preview.texture, image_min, image_max);
                } else {
                    const std::string placeholder = "运行后显示预览";
                    const float placeholder_size = 13.0F * zoom;
                    const ImVec2 text_size = font->CalcTextSizeA(
                        placeholder_size, FLT_MAX, 0.0F, placeholder.c_str());
                    const ImVec2 text_position{
                        box_min.x + ((box_max.x - box_min.x) - text_size.x) * 0.5F,
                        box_min.y + ((box_max.y - box_min.y) - text_size.y) * 0.5F};
                    draw_list->AddText(font, placeholder_size, text_position, subtle_text,
                                       placeholder.c_str());
                }
                break;
            }
        }
    };

    for (const Node& node : graph.nodes()) {
        if (node.id != state.selected_node) {
            draw_node(node);
        }
    }
    if (state.selected_node != 0) {
        if (const Node* selected = graph.find_node(state.selected_node);
            selected != nullptr) {
            draw_node(*selected);
        }
    }

    if (!state.message.empty()) {
        const std::string text =
            fit_text(font, 14.0F, state.message, std::max(50.0F, canvas_size.x - 60.0F));
        const ImVec2 text_size = font->CalcTextSizeA(14.0F, FLT_MAX, 0.0F, text.c_str());
        const ImVec2 banner_min{origin.x + 12.0F, origin.y + 12.0F};
        const ImVec2 banner_max{banner_min.x + text_size.x + 16.0F,
                                banner_min.y + text_size.y + 12.0F};
        draw_list->AddRectFilled(banner_min, banner_max, IM_COL32(126, 34, 34, 235), 4.0F);
        draw_list->AddText(font, 14.0F, ImVec2(banner_min.x + 8.0F, banner_min.y + 6.0F),
                           IM_COL32(255, 224, 224, 255), text.c_str());
    }

    draw_list->PopClipRect();
    ImGui::EndChild();
}

}
