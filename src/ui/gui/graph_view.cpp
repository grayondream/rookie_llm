#include "graph_view.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "imgui_stdlib.h"
#include "ui/model_catalog.h"

namespace rookie::ui::gui {

namespace {

constexpr float kNodeWidth = 200.0F;
constexpr float kHeaderHeight = 32.0F;
constexpr float kFirstSocketY = 54.0F;
constexpr float kSocketSpacing = 24.0F;
constexpr float kControlX = 12.0F;
constexpr float kControlWidth = kNodeWidth - 2.0F * kControlX;
constexpr float kControlHeight = 26.0F;
constexpr float kInputButtonY = 100.0F;
constexpr float kResizeLabelY = 72.0F;
constexpr float kResizeControlY = 88.0F;
constexpr float kResizeHalfWidth = 84.0F;
constexpr float kModelComboY = 78.0F;
constexpr float kModelSliderY = 110.0F;
constexpr float kModelPathY = 142.0F;
constexpr float kModelHintY = 176.0F;
constexpr float kWritePrefixY = 90.0F;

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
            return ImVec2(455.0F, 140.0F);
        case NodeType::OutputPreview:
            return ImVec2(675.0F, 30.0F);
        case NodeType::WriteFile:
            return ImVec2(675.0F, 320.0F);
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

bool point_inside(const ImVec2& point, const ImVec2& minimum, const ImVec2& maximum) {
    return point.x >= minimum.x && point.y >= minimum.y && point.x <= maximum.x &&
           point.y <= maximum.y;
}

bool point_in_widgets(NodeType type, const ImVec2& local) {
    const bool in_x = local.x >= kControlX && local.x <= kControlX + kControlWidth;
    if (!in_x) {
        return false;
    }
    switch (type) {
        case NodeType::ImageInput:
            return local.y >= kInputButtonY - 2.0F &&
                   local.y <= kInputButtonY + kControlHeight + 4.0F;
        case NodeType::Resize:
            return local.y >= kResizeControlY - 2.0F &&
                   local.y <= kResizeControlY + kControlHeight + 4.0F;
        case NodeType::Model:
            return local.y >= kModelComboY - 2.0F &&
                   local.y <= kModelPathY + kControlHeight + 4.0F;
        case NodeType::WriteFile:
            return local.y >= kWritePrefixY - 2.0F &&
                   local.y <= kWritePrefixY + kControlHeight + 4.0F;
        case NodeType::OutputPreview:
            return false;
    }
    return false;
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
            return ImVec2(kNodeWidth, 144.0F);
        case NodeType::Resize:
            return ImVec2(kNodeWidth, 148.0F);
        case NodeType::Model:
            return ImVec2(kNodeWidth, 204.0F);
        case NodeType::OutputPreview:
            return ImVec2(kNodeWidth, 236.0F);
        case NodeType::WriteFile:
            return ImVec2(kNodeWidth, 136.0F);
    }
    return ImVec2(kNodeWidth, 144.0F);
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
                                  static_cast<float>(collision_index) * 215.0F);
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
                position.y += static_cast<float>(input_count++) * 215.0F;
                break;
            case NodeType::Resize:
                position.y += static_cast<float>(resize_count++) * 215.0F;
                break;
            case NodeType::Model:
                position.y += static_cast<float>(model_count++) * 215.0F;
                break;
            case NodeType::OutputPreview:
                position.y += static_cast<float>(preview_count++) * 270.0F;
                break;
            case NodeType::WriteFile:
                position.y += static_cast<float>(write_count++) * 215.0F;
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
    const bool canvas_hovered =
        ImGui::IsWindowHovered() && !state.context_menu_open && !state.node_menu_open;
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

    bool widget_hit = false;
    if (hovered_node != nullptr) {
        const NodeScreenLayout& layout = layouts.at(hovered_node->id);
        const ImVec2 local{(io.MousePos.x - layout.screen_min.x) / state.zoom,
                           (io.MousePos.y - layout.screen_min.y) / state.zoom};
        widget_hit = point_in_widgets(hovered_node->type, local);
    }
    const bool item_active = ImGui::IsAnyItemActive();

    const auto world_mouse = [&]() {
        return ImVec2((io.MousePos.x - origin.x - state.pan.x) / state.zoom,
                      (io.MousePos.y - origin.y - state.pan.y) / state.zoom);
    };
    const auto request_file_picker = [&](NodeId node, FilePickerTarget target) {
        state.selected_node = node;
        state.message.clear();
        events.open_file_picker = true;
        events.file_picker_node = node;
        events.file_picker_target = target;
    };
    const auto remove_node_from_view = [&](NodeId node_id) {
        const auto status = graph.remove_node(node_id);
        if (status.ok()) {
            if (state.selected_node == node_id) {
                state.selected_node = 0;
            }
            state.positions.erase(node_id);
            if (state.drag_node == node_id) {
                state.dragging = false;
            }
            if (state.link_from_node == node_id) {
                state.linking = false;
            }
            if (state.node_menu_node == node_id) {
                state.node_menu_node = 0;
            }
            state.message.clear();
        } else {
            state.message = status.message;
        }
    };
    bool open_context_menu_request = false;
    bool open_node_menu_request = false;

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
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            if (hovered_node != nullptr) {
                state.selected_node = hovered_node->id;
                state.node_menu_node = hovered_node->id;
                state.context_menu_world = world_mouse();
                open_node_menu_request = true;
            } else if (!item_active) {
                state.context_menu_world = world_mouse();
                open_context_menu_request = true;
            }
        } else if (!item_active) {
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                if (socket_hit.valid && socket_hit.output) {
                    state.linking = true;
                    state.link_from_node = socket_hit.node;
                    state.link_from_output = socket_hit.index;
                    state.selected_node = socket_hit.node;
                    state.message.clear();
                } else if (hovered_node != nullptr) {
                    state.selected_node = hovered_node->id;
                    if (widget_hit) {
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                            hovered_node->type == NodeType::ImageInput) {
                            request_file_picker(hovered_node->id,
                                                FilePickerTarget::InputImage);
                        }
                    } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                               hovered_node->type == NodeType::Model) {
                        events.open_model_detail = true;
                        events.detail_node = hovered_node->id;
                    } else if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) &&
                               hovered_node->type == NodeType::ImageInput) {
                        request_file_picker(hovered_node->id,
                                            FilePickerTarget::InputImage);
                    } else {
                        const auto position = state.positions.find(hovered_node->id);
                        if (position != state.positions.end()) {
                            const ImVec2 mouse = world_mouse();
                            state.drag_offset =
                                ImVec2(mouse.x - position->second.x,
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
            } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
                state.panning = true;
                state.pan_button = ImGuiMouseButton_Middle;
            }
        }
    }

    if (canvas_hovered && !io.WantTextInput && state.selected_node != 0 &&
        ImGui::IsKeyPressed(ImGuiKey_Delete, false)) {
        remove_node_from_view(state.selected_node);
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

        const float content_max_width = kControlWidth * zoom;
        const auto draw_local = [&](float local_x, float local_y, const std::string& text,
                                    float font_size, ImU32 color) {
            const ImVec2 screen{layout.screen_min.x + local_x * zoom,
                                layout.screen_min.y + local_y * zoom};
            const std::string clipped = fit_text(font, font_size, text, content_max_width);
            draw_list->AddText(font, font_size, screen, color, clipped.c_str());
        };

        const ImU32 body_text = IM_COL32(205, 212, 224, 255);
        const ImU32 subtle_text = IM_COL32(150, 160, 178, 255);
        const ImU32 error_text = IM_COL32(255, 120, 120, 255);
        const float small_size = 11.0F * zoom;
        switch (node.type) {
            case NodeType::ImageInput:
                draw_local(kControlX, 78.0F,
                           filename_or(node.input_path, "未选择输入文件"), body_size,
                           body_text);
                break;
            case NodeType::Resize: {
                draw_local(kControlX, kResizeLabelY, "宽度", small_size, subtle_text);
                draw_local(kControlX + kResizeHalfWidth + 8.0F, kResizeLabelY, "高度",
                           small_size, subtle_text);
                const bool valid = node.width > 0 && node.height > 0 &&
                                   node.width % 32 == 0 && node.height % 32 == 0;
                if (!valid) {
                    draw_local(kControlX, 122.0F, "宽高需为 32 的倍数", small_size,
                               error_text);
                }
                break;
            }
            case NodeType::Model: {
                const ModelInfo* info = find_model_info(node.model_type);
                if (info == nullptr) {
                    draw_local(kControlX, kModelHintY,
                               "不支持的模型类型", small_size, error_text);
                } else {
                    draw_local(kControlX, kModelHintY, "双击查看完整结构", small_size,
                               subtle_text);
                }
                break;
            }
            case NodeType::WriteFile:
                draw_local(kControlX, 72.0F, "输出前缀", small_size, subtle_text);
                break;
            case NodeType::OutputPreview: {
                const ImVec2 box_min{
                    layout.screen_min.x + 12.0F * zoom,
                    layout.screen_min.y + 74.0F * zoom};
                const ImVec2 box_max{
                    layout.screen_min.x + (layout.world_size.x - 12.0F) * zoom,
                    layout.screen_min.y + (layout.world_size.y - 12.0F) * zoom};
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

    const auto submit_node_widgets = [&](const Node& node) {
        const auto layout_iterator = layouts.find(node.id);
        if (layout_iterator == layouts.end()) {
            return;
        }
        Node* mutable_node = graph.find_node(node.id);
        if (mutable_node == nullptr) {
            return;
        }
        const NodeScreenLayout& layout = layout_iterator->second;
        ImGui::PushID(static_cast<int>(node.id));
        ImGui::PushFont(font, 13.0F * zoom);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
                            ImVec2(5.0F * zoom, 2.0F * zoom));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                            ImVec2(6.0F * zoom, 4.0F * zoom));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0F * zoom);
        const auto place = [&](float local_x, float local_y) {
            ImGui::SetCursorScreenPos(
                ImVec2(layout.screen_min.x + local_x * zoom,
                       layout.screen_min.y + local_y * zoom));
        };
        switch (node.type) {
            case NodeType::ImageInput:
                place(kControlX, kInputButtonY);
                if (ImGui::Button("选择输入文件",
                                  ImVec2(kControlWidth * zoom, kControlHeight * zoom))) {
                    request_file_picker(node.id, FilePickerTarget::InputImage);
                }
                break;
            case NodeType::Resize: {
                place(kControlX, kResizeControlY);
                ImGui::SetNextItemWidth(kResizeHalfWidth * zoom);
                ImGui::InputInt("##width", &mutable_node->width, 32, 128);
                place(kControlX + kResizeHalfWidth + 8.0F, kResizeControlY);
                ImGui::SetNextItemWidth(kResizeHalfWidth * zoom);
                ImGui::InputInt("##height", &mutable_node->height, 32, 128);
                break;
            }
            case NodeType::Model: {
                place(kControlX, kModelComboY);
                ImGui::SetNextItemWidth(kControlWidth * zoom);
                const ModelInfo* info = find_model_info(mutable_node->model_type);
                const std::string preview =
                    info != nullptr
                        ? info->display_name
                        : mutable_node->model_type + "（不支持）";
                if (ImGui::BeginCombo("##model_type", preview.c_str())) {
                    for (const ModelInfo& item : supported_models()) {
                        const bool selected = mutable_node->model_type == item.type;
                        if (ImGui::Selectable(item.display_name.c_str(), selected)) {
                            const std::string old_default =
                                default_model_path(mutable_node->model_type);
                            if (mutable_node->model_path.empty() ||
                                mutable_node->model_path == old_default) {
                                mutable_node->model_path = item.default_path;
                            }
                            mutable_node->model_type = item.type;
                        }
                        if (selected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
                place(kControlX, kModelSliderY);
                ImGui::SetNextItemWidth(kControlWidth * zoom);
                ImGui::SliderFloat("##threshold", &mutable_node->threshold, 0.0F, 1.0F,
                                   "阈值 %.2f");
                place(kControlX, kModelPathY);
                ImGui::SetNextItemWidth((kControlWidth - 32.0F) * zoom);
                ImGui::InputTextWithHint("##model_path", "权重路径",
                                         &mutable_node->model_path);
                place(kControlX + kControlWidth - 28.0F, kModelPathY);
                if (ImGui::Button("...",
                                  ImVec2(28.0F * zoom, kControlHeight * zoom))) {
                    request_file_picker(node.id, FilePickerTarget::ModelWeights);
                }
                break;
            }
            case NodeType::WriteFile:
                place(kControlX, kWritePrefixY);
                ImGui::SetNextItemWidth(kControlWidth * zoom);
                ImGui::InputTextWithHint("##output_prefix", "留空默认 res/result/<输入名>",
                                         &mutable_node->output_prefix);
                break;
            case NodeType::OutputPreview:
                break;
        }
        ImGui::PopStyleVar(3);
        ImGui::PopFont();
        ImGui::PopID();
    };

    for (const Node& node : graph.nodes()) {
        if (node.id != state.selected_node) {
            submit_node_widgets(node);
        }
    }
    if (state.selected_node != 0) {
        if (const Node* selected = graph.find_node(state.selected_node);
            selected != nullptr) {
            submit_node_widgets(*selected);
        }
    }

    if (open_context_menu_request) {
        ImGui::OpenPopup("##canvas_add_node_menu");
        state.context_menu_open = true;
    }
    if (open_node_menu_request) {
        ImGui::OpenPopup("##node_context_menu");
        state.node_menu_open = true;
    }
    if (state.context_menu_open) {
        if (ImGui::BeginPopup("##canvas_add_node_menu")) {
            ImGui::TextDisabled("在鼠标位置添加节点");
            ImGui::Separator();
            const NodeType addable[] = {NodeType::ImageInput, NodeType::Resize,
                                        NodeType::Model, NodeType::OutputPreview,
                                        NodeType::WriteFile};
            for (NodeType type : addable) {
                const std::string label{to_string(type)};
                if (ImGui::MenuItem(label.c_str())) {
                    const NodeId new_id = graph.add_node(type);
                    state.positions[new_id] = state.context_menu_world;
                    state.selected_node = new_id;
                    state.message.clear();
                }
            }
            ImGui::EndPopup();
        } else {
            state.context_menu_open = false;
        }
    }
    if (state.node_menu_open) {
        if (ImGui::BeginPopup("##node_context_menu")) {
            Node* node = graph.find_node(state.node_menu_node);
            if (node != nullptr) {
                const std::string header = "节点 #" + std::to_string(node->id) + " · " +
                                           std::string(to_string(node->type));
                ImGui::TextDisabled("%s", header.c_str());
                ImGui::Separator();
                if (ImGui::MenuItem("编辑")) {
                    state.selected_node = node->id;
                    events.edit_node = true;
                    events.edit_node_id = node->id;
                }
                if (ImGui::MenuItem("删除")) {
                    remove_node_from_view(node->id);
                }
            }
            ImGui::EndPopup();
        } else {
            state.node_menu_open = false;
            state.node_menu_node = 0;
        }
    }

    ImGui::EndChild();
}

}
