#include "app.h"

#include <SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

#include "file_browser.h"
#include "graph_view.h"
#include "imgui.h"
#include "imgui_impl_sdl2.h"
#include "imgui_impl_sdlrenderer2.h"
#include "imgui_stdlib.h"
#include "texture.h"
#include "ui/graph.h"
#include "ui/model_catalog.h"
#include "ui/pipeline.h"
#include "ui/process.h"

namespace rookie::ui::gui {

namespace {

enum class RunStatus {
    Idle,
    Running,
    Succeeded,
    Failed,
};

struct RunState {
    RunStatus status{RunStatus::Idle};
    std::string message{"就绪"};
    std::string log;
    std::string overlay_path;
    std::string mask_path;
    bool has_preview{false};
    bool new_result{false};
};

struct RunSnapshot {
    RunStatus status{RunStatus::Idle};
    std::string message;
    std::string log;
    std::string overlay_path;
    std::string mask_path;
};

void configure_style() {
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowPadding = ImVec2(10.0F, 10.0F);
    style.FramePadding = ImVec2(8.0F, 5.0F);
    style.ItemSpacing = ImVec2(8.0F, 7.0F);
    style.WindowRounding = 8.0F;
    style.ChildRounding = 6.0F;
    style.FrameRounding = 5.0F;
    style.GrabRounding = 4.0F;
    style.Colors[ImGuiCol_Text] = ImVec4(0.91F, 0.93F, 0.96F, 1.0F);
    style.Colors[ImGuiCol_TextDisabled] = ImVec4(0.55F, 0.59F, 0.66F, 1.0F);
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.075F, 0.085F, 0.105F, 1.0F);
    style.Colors[ImGuiCol_ChildBg] = ImVec4(0.095F, 0.108F, 0.135F, 1.0F);
    style.Colors[ImGuiCol_PopupBg] = ImVec4(0.10F, 0.115F, 0.145F, 1.0F);
    style.Colors[ImGuiCol_Border] = ImVec4(0.22F, 0.25F, 0.31F, 1.0F);
    style.Colors[ImGuiCol_FrameBg] = ImVec4(0.14F, 0.16F, 0.21F, 1.0F);
    style.Colors[ImGuiCol_FrameBgHovered] = ImVec4(0.19F, 0.22F, 0.29F, 1.0F);
    style.Colors[ImGuiCol_FrameBgActive] = ImVec4(0.22F, 0.26F, 0.34F, 1.0F);
    style.Colors[ImGuiCol_Button] = ImVec4(0.20F, 0.27F, 0.39F, 1.0F);
    style.Colors[ImGuiCol_ButtonHovered] = ImVec4(0.27F, 0.36F, 0.52F, 1.0F);
    style.Colors[ImGuiCol_ButtonActive] = ImVec4(0.18F, 0.30F, 0.48F, 1.0F);
    style.Colors[ImGuiCol_Header] = ImVec4(0.22F, 0.29F, 0.41F, 1.0F);
    style.Colors[ImGuiCol_HeaderHovered] = ImVec4(0.29F, 0.39F, 0.55F, 1.0F);
    style.Colors[ImGuiCol_HeaderActive] = ImVec4(0.24F, 0.36F, 0.52F, 1.0F);
    style.Colors[ImGuiCol_Separator] = ImVec4(0.22F, 0.25F, 0.31F, 1.0F);
}

void configure_fonts() {
    ImGuiIO& io = ImGui::GetIO();
    const char* candidates[] = {
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    };
    const ImWchar* ranges = io.Fonts->GetGlyphRangesChineseSimplifiedCommon();
    for (const char* path : candidates) {
        std::error_code error;
        if (std::filesystem::exists(path, error)) {
            ImFont* font = io.Fonts->AddFontFromFileTTF(path, 18.0F, nullptr, ranges);
            if (font != nullptr) {
                return;
            }
        }
    }
    io.Fonts->AddFontDefault();
}

GraphPreview make_preview(const ImageTexture& texture) {
    GraphPreview preview;
    if (texture.valid()) {
        preview.texture = ImTextureRef{static_cast<ImTextureID>(
            reinterpret_cast<std::uintptr_t>(texture.get()))};
        preview.width = texture.width();
        preview.height = texture.height();
    }
    return preview;
}

ImVec2 fit_image(const GraphPreview& preview, float max_width, float max_height) {
    if (!preview.valid()) {
        return ImVec2(0.0F, 0.0F);
    }
    const float aspect =
        static_cast<float>(preview.width) / static_cast<float>(preview.height);
    float width = max_width;
    float height = width / aspect;
    if (height > max_height) {
        height = max_height;
        width = height * aspect;
    }
    return ImVec2(width, height);
}

std::filesystem::path inference_executable_path() {
    if (const char* value = std::getenv("ROOKIE_APP");
        value != nullptr && value[0] != '\0') {
        return std::filesystem::path{value};
    }
    std::error_code error;
    const std::filesystem::path self =
        std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) {
        const std::filesystem::path sibling = self.parent_path() / "rookie_app";
        if (std::filesystem::exists(sibling, error)) {
            return sibling;
        }
    }
    return std::filesystem::path{"rookie_app"};
}

class Application {
public:
    void initialize() {
        graph_ = make_default_graph();
        layout_default_graph(graph_, view_);
        view_.selected_node = node_ids_of_type(graph_, NodeType::Model).front();
    }

    void poll_run_result(SDL_Renderer* renderer) {
        std::string overlay_path;
        bool has_preview = false;
        {
            std::lock_guard<std::mutex> lock(run_mutex_);
            if (!run_state_.new_result) {
                return;
            }
            run_state_.new_result = false;
            overlay_path = run_state_.overlay_path;
            has_preview = run_state_.has_preview;
        }
        if (!has_preview) {
            result_texture_.clear();
            return;
        }
        if (!result_texture_.load(renderer, overlay_path)) {
            std::lock_guard<std::mutex> lock(run_mutex_);
            run_state_.message = "完成，但预览图加载失败";
        }
    }

    void draw() {
        const ImGuiViewport* viewport = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(viewport->Pos);
        ImGui::SetNextWindowSize(viewport->Size);
        ImGui::Begin("##rookie_ui_main", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                         ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                         ImGuiWindowFlags_NoBringToFrontOnFocus |
                         ImGuiWindowFlags_NoScrollbar);

        draw_toolbar();
        const ImVec2 available = ImGui::GetContentRegionAvail();
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float left_width = 190.0F;
        const float right_width = 310.0F;
        float canvas_width =
            available.x - left_width - right_width - spacing * 2.0F;
        if (canvas_width < 320.0F) {
            canvas_width = std::max(160.0F, available.x - left_width - spacing);
        }

        ImGui::BeginChild("##left_panel", ImVec2(left_width, available.y), true);
        draw_palette();
        ImGui::EndChild();
        ImGui::SameLine();

        GraphViewEvents events;
        draw_graph_view(graph_, view_, make_preview(result_texture_),
                        ImVec2(canvas_width, available.y), events);
        ImGui::SameLine();

        ImGui::BeginChild("##right_panel", ImVec2(right_width, available.y), true);
        draw_inspector();
        ImGui::EndChild();

        if (events.open_file_picker) {
            if (Node* node = graph_.find_node(events.file_picker_node);
                node != nullptr) {
                file_browser_target_ = node->id;
                if (events.file_picker_target == FilePickerTarget::ModelWeights) {
                    file_browser_filter_ = FileFilter::ModelWeights;
                    file_browser_.open(node->model_path, FileFilter::ModelWeights);
                } else {
                    file_browser_filter_ = FileFilter::Images;
                    file_browser_.open(node->input_path, FileFilter::Images);
                }
            }
        }
        std::string chosen_path;
        if (file_browser_.draw(chosen_path)) {
            if (Node* node = graph_.find_node(file_browser_target_);
                node != nullptr) {
                if (file_browser_filter_ == FileFilter::ModelWeights) {
                    node->model_path = std::move(chosen_path);
                } else {
                    node->input_path = std::move(chosen_path);
                }
            }
        }
        if (events.open_model_detail) {
            detail_model_node_ = events.detail_node;
            open_model_detail_ = true;
        }
        if (events.edit_node) {
            edit_node_ = events.edit_node_id;
            open_edit_node_ = true;
        }
        draw_model_detail_popup();
        draw_edit_node_popup();
        ImGui::End();
    }

private:
    RunSnapshot snapshot_run() {
        std::lock_guard<std::mutex> lock(run_mutex_);
        return RunSnapshot{run_state_.status, run_state_.message, run_state_.log,
                           run_state_.overlay_path, run_state_.mask_path};
    }

    RunStatus current_status() {
        std::lock_guard<std::mutex> lock(run_mutex_);
        return run_state_.status;
    }

    void set_run_failure(const std::string& message, const std::string& log) {
        std::lock_guard<std::mutex> lock(run_mutex_);
        run_state_.status = RunStatus::Failed;
        run_state_.message = message;
        run_state_.log = log;
        run_state_.new_result = false;
    }

    void set_run_success(const std::filesystem::path& cache_prefix, bool has_preview,
                         const std::string& log) {
        std::lock_guard<std::mutex> lock(run_mutex_);
        run_state_.status = RunStatus::Succeeded;
        run_state_.message = "完成";
        run_state_.log = log;
        run_state_.overlay_path = cache_prefix.string() + "_overlay.png";
        run_state_.mask_path = cache_prefix.string() + "_mask.png";
        run_state_.has_preview = has_preview;
        run_state_.new_result = true;
    }

    void reset_graph() {
        graph_ = make_default_graph();
        view_ = GraphViewState{};
        layout_default_graph(graph_, view_);
        const auto models = node_ids_of_type(graph_, NodeType::Model);
        view_.selected_node = models.empty() ? 0 : models.front();
        detail_model_node_ = 0;
        open_model_detail_ = false;
        edit_node_ = 0;
        open_edit_node_ = false;
        file_browser_target_ = 0;
        file_browser_filter_ = FileFilter::Images;
        result_texture_.clear();
        std::lock_guard<std::mutex> lock(run_mutex_);
        run_state_.status = RunStatus::Idle;
        run_state_.message = "已重置默认图";
        run_state_.log.clear();
        run_state_.overlay_path.clear();
        run_state_.mask_path.clear();
        run_state_.has_preview = false;
        run_state_.new_result = false;
    }

    void start_run() {
        if (current_status() == RunStatus::Running) {
            return;
        }
        const auto planned = plan_pipeline(graph_);
        if (!planned.ok()) {
            set_run_failure(planned.status().message, {});
            return;
        }
        const PipelinePlan plan = planned.value();
        std::error_code error;
        if (!std::filesystem::exists(plan.input_path, error)) {
            set_run_failure("输入图像不存在: " + plan.input_path, {});
            return;
        }
        if (!plan.model_path.empty() &&
            !std::filesystem::exists(plan.model_path, error)) {
            set_run_failure("模型权重不存在: " + plan.model_path, {});
            return;
        }
        const std::filesystem::path cache_directory =
            std::filesystem::temp_directory_path(error) / "rookie_ui" /
            ("run_" + std::to_string(static_cast<long long>(getpid())) + "_" +
             std::to_string(++run_counter_));
        std::filesystem::remove_all(cache_directory, error);
        std::filesystem::create_directories(cache_directory, error);
        if (error) {
            set_run_failure("无法创建临时目录: " + error.message(), {});
            return;
        }
        const std::filesystem::path cache_prefix = cache_directory / "result";
        const auto command = build_inference_command(plan, cache_prefix);
        if (!command.ok()) {
            set_run_failure(command.status().message, {});
            return;
        }
        std::vector<std::string> output_prefixes;
        output_prefixes.reserve(plan.write_targets.size());
        for (const WriteTarget& target : plan.write_targets) {
            output_prefixes.push_back(resolve_output_prefix(plan, target.output_prefix));
        }
        const bool has_preview = !plan.preview_nodes.empty();
        result_texture_.clear();
        {
            std::lock_guard<std::mutex> lock(run_mutex_);
            run_state_.status = RunStatus::Running;
            run_state_.message = "推理中...";
            run_state_.log.clear();
            run_state_.overlay_path.clear();
            run_state_.mask_path.clear();
            run_state_.has_preview = false;
            run_state_.new_result = false;
        }
        const std::filesystem::path executable = inference_executable_path();
        const std::vector<std::string> arguments = command.value().arguments;
        worker_ = std::jthread(
            [this, executable, arguments, cache_prefix, output_prefixes, has_preview]() {
                const auto process = run_process(executable, arguments);
                if (!process.ok()) {
                    set_run_failure("启动推理进程失败: " + process.status().message, {});
                    return;
                }
                if (process.value().exit_code != 0) {
                    const std::string detail =
                        last_non_empty_line(process.value().output);
                    std::string message =
                        "推理失败，退出码 " +
                        std::to_string(process.value().exit_code);
                    if (!detail.empty()) {
                        message += ": " + detail;
                    }
                    set_run_failure(message, process.value().output);
                    return;
                }
                if (!output_prefixes.empty()) {
                    const auto copied =
                        copy_inference_outputs(cache_prefix, output_prefixes);
                    if (!copied.ok()) {
                        set_run_failure("写文件失败: " + copied.message,
                                        process.value().output);
                        return;
                    }
                }
                set_run_success(cache_prefix, has_preview, process.value().output);
            });
    }

    ImVec2 spawn_position(NodeType type) const {
        ImVec2 center{120.0F, 120.0F};
        if (view_.canvas_size.x > 1.0F && view_.canvas_size.y > 1.0F) {
            center = ImVec2((view_.canvas_size.x * 0.5F - view_.pan.x) / view_.zoom,
                            (view_.canvas_size.y * 0.5F - view_.pan.y) / view_.zoom);
        }
        const ImVec2 size = node_size(type);
        const float offset = static_cast<float>(graph_.nodes().size() % 6U) * 22.0F;
        return ImVec2(center.x - size.x * 0.5F + offset,
                      center.y - size.y * 0.5F + offset);
    }

    void draw_toolbar() {
        const RunSnapshot snapshot = snapshot_run();
        if (snapshot.status == RunStatus::Running) {
            ImGui::BeginDisabled();
            ImGui::Button("运行中...");
            ImGui::EndDisabled();
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.19F, 0.46F, 0.31F, 1.0F));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24F, 0.57F, 0.39F, 1.0F));
            if (ImGui::Button("运行")) {
                start_run();
            }
            ImGui::PopStyleColor(2);
        }
        ImGui::SameLine();
        if (snapshot.status == RunStatus::Running) {
            ImGui::BeginDisabled();
            ImGui::Button("重置默认图");
            ImGui::EndDisabled();
        } else if (ImGui::Button("重置默认图")) {
            reset_graph();
        }
        ImGui::SameLine();
        ImVec4 status_color(0.72F, 0.75F, 0.82F, 1.0F);
        if (snapshot.status == RunStatus::Running) {
            status_color = ImVec4(0.95F, 0.75F, 0.30F, 1.0F);
        } else if (snapshot.status == RunStatus::Succeeded) {
            status_color = ImVec4(0.45F, 0.85F, 0.55F, 1.0F);
        } else if (snapshot.status == RunStatus::Failed) {
            status_color = ImVec4(1.0F, 0.45F, 0.45F, 1.0F);
        }
        ImGui::TextColored(status_color, "%s", snapshot.message.c_str());
        ImGui::SameLine();
        ImGui::TextDisabled("| 输入 -> Resize -> 模型 -> 输出预览 / 写文件");
    }

    void draw_palette() {
        ImGui::TextUnformatted("节点");
        ImGui::Separator();
        const NodeType node_types[] = {NodeType::ImageInput, NodeType::Resize,
                                       NodeType::Model, NodeType::OutputPreview,
                                       NodeType::WriteFile};
        for (NodeType type : node_types) {
            const std::string label = "+ " + std::string(to_string(type));
            if (ImGui::Button(label.c_str(), ImVec2(-1.0F, 0.0F))) {
                const NodeId id = graph_.add_node(type);
                view_.positions[id] = spawn_position(type);
                view_.selected_node = id;
            }
        }
        ImGui::Separator();
        ImGui::TextDisabled("操作提示");
        ImGui::TextWrapped(
            "右键画布打开菜单添加节点；右键节点打开菜单可编辑或删除；拖动节点移动；"
            "从右侧输出圆点拖到左侧输入圆点连线；滚轮缩放；左键空白处或中键拖动平移。"
            "节点上的参数可直接修改，双击输入节点选择图片，双击模型节点查看完整结构。");
        ImGui::Separator();
        ImGui::TextDisabled("推理在独立 rookie_app 子进程中执行。");
    }

    void draw_node_fields(Node* node, bool close_edit_on_browser = false) {
        if (node->type == NodeType::ImageInput) {
            ImGui::InputText("输入文件", &node->input_path);
            if (ImGui::Button("选择输入文件...", ImVec2(-1.0F, 0.0F))) {
                file_browser_target_ = node->id;
                file_browser_filter_ = FileFilter::Images;
                file_browser_.open(node->input_path, FileFilter::Images);
                if (close_edit_on_browser) {
                    ImGui::CloseCurrentPopup();
                }
            }
            if (node->input_path.empty()) {
                ImGui::TextColored(ImVec4(1.0F, 0.55F, 0.45F, 1.0F),
                                   "请选择输入图像");
            }
        } else if (node->type == NodeType::Resize) {
            ImGui::InputInt("宽度", &node->width, 32, 128);
            ImGui::InputInt("高度", &node->height, 32, 128);
            const bool valid = node->width > 0 && node->height > 0 &&
                               node->width % 32 == 0 && node->height % 32 == 0;
            if (!valid) {
                ImGui::TextColored(ImVec4(1.0F, 0.55F, 0.45F, 1.0F),
                                   "宽高必须为 32 的正整数倍");
            }
        } else if (node->type == NodeType::Model) {
            const ModelInfo* current_info = find_model_info(node->model_type);
            const std::string preview =
                current_info != nullptr
                    ? current_info->display_name
                    : node->model_type + "（不支持）";
            if (ImGui::BeginCombo("模型类型", preview.c_str())) {
                for (const ModelInfo& item : supported_models()) {
                    const bool selected = node->model_type == item.type;
                    if (ImGui::Selectable(item.display_name.c_str(), selected)) {
                        const std::string old_default =
                            default_model_path(node->model_type);
                        if (node->model_path.empty() ||
                            node->model_path == old_default) {
                            node->model_path = item.default_path;
                        }
                        node->model_type = item.type;
                    }
                    if (selected) {
                        ImGui::SetItemDefaultFocus();
                    }
                }
                ImGui::EndCombo();
            }
            if (find_model_info(node->model_type) == nullptr) {
                ImGui::TextColored(ImVec4(1.0F, 0.45F, 0.45F, 1.0F),
                                   "不支持的模型类型，运行时会直接报错");
            }
            ImGui::InputText("权重路径", &node->model_path);
            if (ImGui::Button("选择权重文件...", ImVec2(-1.0F, 0.0F))) {
                file_browser_target_ = node->id;
                file_browser_filter_ = FileFilter::ModelWeights;
                file_browser_.open(node->model_path, FileFilter::ModelWeights);
                if (close_edit_on_browser) {
                    ImGui::CloseCurrentPopup();
                }
            }
            if (ImGui::Button("恢复默认权重", ImVec2(-1.0F, 0.0F))) {
                node->model_path = default_model_path(node->model_type);
            }
            ImGui::SliderFloat("阈值", &node->threshold, 0.0F, 1.0F, "%.2f");
            ImGui::TextWrapped(
                "双击画布中的模型节点可查看完整模型结构和最新结果。");
        } else if (node->type == NodeType::OutputPreview) {
            if (result_texture_.valid()) {
                const GraphPreview preview = make_preview(result_texture_);
                const ImVec2 size = fit_image(preview, 280.0F, 180.0F);
                ImGui::Image(preview.texture, size);
                ImGui::TextDisabled("最新推理 overlay 预览");
            } else {
                ImGui::TextDisabled("尚无预览结果");
            }
        } else if (node->type == NodeType::WriteFile) {
            ImGui::InputTextWithHint("输出前缀", "留空则 res/result/<输入文件名>",
                                     &node->output_prefix);
            ImGui::TextWrapped(
                "会写出 <前缀>_mask.png 和 <前缀>_overlay.png。前缀目录会自动创建。");
        }
    }

    void draw_edit_node_popup() {
        constexpr const char* kTitle = "编辑节点";
        if (open_edit_node_) {
            ImGui::OpenPopup(kTitle);
            open_edit_node_ = false;
        }
        if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            return;
        }
        Node* node = graph_.find_node(edit_node_);
        if (node != nullptr) {
            const std::string type_name{to_string(node->type)};
            ImGui::Text("类型: %s | 节点 #%lld", type_name.c_str(),
                        static_cast<long long>(node->id));
            ImGui::Separator();
            ImGui::PushItemWidth(380.0F);
            draw_node_fields(node, true);
            ImGui::PopItemWidth();
            ImGui::Separator();
            if (ImGui::Button("完成", ImVec2(120.0F, 0.0F))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if (ImGui::Button("删除节点", ImVec2(120.0F, 0.0F))) {
                const NodeId removed_id = node->id;
                if (graph_.remove_node(removed_id).ok()) {
                    view_.selected_node = 0;
                    view_.positions.erase(removed_id);
                }
                edit_node_ = 0;
                ImGui::CloseCurrentPopup();
            }
        } else {
            ImGui::TextDisabled("节点已不存在");
            ImGui::Separator();
            if (ImGui::Button("关闭")) {
                ImGui::CloseCurrentPopup();
            }
        }
        ImGui::EndPopup();
    }

    void draw_inspector() {
        ImGui::TextUnformatted("属性");
        ImGui::Separator();
        Node* node = view_.selected_node == 0 ? nullptr : graph_.find_node(view_.selected_node);
        if (node == nullptr) {
            ImGui::TextDisabled("未选择节点\n点击画布中的节点查看和编辑属性。");
        } else {
            const std::string type_name{to_string(node->type)};
            ImGui::Text("类型: %s", type_name.c_str());
            ImGui::TextDisabled("节点 #%lld", static_cast<long long>(node->id));
            ImGui::Separator();
            draw_node_fields(node);
            ImGui::Separator();
            if (ImGui::Button("删除节点", ImVec2(-1.0F, 0.0F))) {
                const NodeId removed_id = node->id;
                if (graph_.remove_node(removed_id).ok()) {
                    view_.selected_node = 0;
                    view_.positions.erase(removed_id);
                }
                return;
            }
        }

        ImGui::SeparatorText("运行状态");
        const RunSnapshot snapshot = snapshot_run();
        ImGui::TextWrapped("%s", snapshot.message.c_str());
        if (!snapshot.overlay_path.empty()) {
            ImGui::TextWrapped("缓存预览: %s", snapshot.overlay_path.c_str());
        }
        if (!snapshot.mask_path.empty()) {
            ImGui::TextWrapped("缓存 mask: %s", snapshot.mask_path.c_str());
        }
        if (!snapshot.log.empty()) {
            ImGui::SeparatorText("日志");
            ImGui::BeginChild("##run_log", ImVec2(0.0F, 170.0F), true);
            ImGui::TextWrapped("%s", snapshot.log.c_str());
            ImGui::EndChild();
        }
    }

    void draw_model_detail_popup() {
        constexpr const char* kTitle = "模型结构 / 结果";
        if (open_model_detail_) {
            ImGui::OpenPopup(kTitle);
            open_model_detail_ = false;
        }
        if (!ImGui::BeginPopupModal(kTitle, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            return;
        }
        const Node* node = graph_.find_node(detail_model_node_);
        const ModelInfo* info =
            node != nullptr ? find_model_info(node->model_type) : nullptr;
        if (node != nullptr) {
            ImGui::Text("模型: %s (%s)",
                        info != nullptr ? info->display_name.c_str()
                                        : node->model_type.c_str(),
                        node->model_type.c_str());
            ImGui::Text("权重: %s", node->model_path.c_str());
            ImGui::Text("阈值: %.2f", node->threshold);
            if (info != nullptr) {
                ImGui::Text("默认输入: %dx%d | 归一化: %s", info->default_width,
                            info->default_height, info->normalization.c_str());
            } else {
                ImGui::TextColored(ImVec4(1.0F, 0.45F, 0.45F, 1.0F),
                                   "不支持的模型类型: %s", node->model_type.c_str());
            }
        }
        ImGui::Separator();
        ImGui::BeginChild("##model_structure_panel", ImVec2(600.0F, 430.0F), true);
        ImGui::SeparatorText("模型完整结构");
        if (info != nullptr) {
            for (const std::string& line : info->architecture_lines) {
                ImGui::TextWrapped("%s", line.c_str());
            }
        } else {
            ImGui::TextWrapped("该模型类型不在支持列表中，运行时会直接报错。");
        }
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("##model_result_panel", ImVec2(420.0F, 430.0F), true);
        ImGui::SeparatorText("最新结果");
        const RunSnapshot snapshot = snapshot_run();
        if (result_texture_.valid()) {
            const GraphPreview preview = make_preview(result_texture_);
            const ImVec2 size = fit_image(preview, 400.0F, 370.0F);
            ImGui::Image(preview.texture, size);
            if (!snapshot.overlay_path.empty()) {
                ImGui::TextWrapped("%s", snapshot.overlay_path.c_str());
            }
        } else {
            ImGui::Dummy(ImVec2(400.0F, 330.0F));
            ImGui::TextDisabled("尚无模型结果。运行后这里将显示最新结果。");
        }
        ImGui::EndChild();
        ImGui::Separator();
        if (ImGui::Button("关闭")) {
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    NodeGraph graph_;
    GraphViewState view_;
    FileBrowser file_browser_;
    FileFilter file_browser_filter_{FileFilter::Images};
    NodeId file_browser_target_{0};
    ImageTexture result_texture_;
    std::mutex run_mutex_;
    RunState run_state_;
    std::jthread worker_;
    int run_counter_{0};
    bool open_model_detail_{false};
    NodeId detail_model_node_{0};
    bool open_edit_node_{false};
    NodeId edit_node_{0};
};

}

int run_application() {
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::fprintf(stderr, "failed to initialize SDL: %s\n", SDL_GetError());
        return 1;
    }
    SDL_SetHint(SDL_HINT_IME_SHOW_UI, "1");
    SDL_Window* window = SDL_CreateWindow(
        "Rookie LLM Studio", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 1440, 900,
        SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
    if (window == nullptr) {
        std::fprintf(stderr, "failed to create window: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }
    SDL_Renderer* renderer =
        SDL_CreateRenderer(window, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (renderer == nullptr) {
        renderer = SDL_CreateRenderer(window, -1, SDL_RENDERER_SOFTWARE);
    }
    if (renderer == nullptr) {
        std::fprintf(stderr, "failed to create renderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    configure_style();
    configure_fonts();
    if (!ImGui_ImplSDL2_InitForSDLRenderer(window, renderer) ||
        !ImGui_ImplSDLRenderer2_Init(renderer)) {
        std::fprintf(stderr, "failed to initialize ImGui backends\n");
        ImGui::DestroyContext();
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    {
        Application app;
        app.initialize();
        bool running = true;
        while (running) {
            SDL_Event event;
            while (SDL_PollEvent(&event) != 0) {
                ImGui_ImplSDL2_ProcessEvent(&event);
                if (event.type == SDL_QUIT) {
                    running = false;
                } else if (event.type == SDL_WINDOWEVENT &&
                           event.window.event == SDL_WINDOWEVENT_CLOSE &&
                           event.window.windowID == SDL_GetWindowID(window)) {
                    running = false;
                }
            }
            ImGui_ImplSDLRenderer2_NewFrame();
            ImGui_ImplSDL2_NewFrame();
            ImGui::NewFrame();
            app.poll_run_result(renderer);
            app.draw();
            ImGui::Render();
            SDL_SetRenderDrawColor(renderer, 12, 13, 17, 255);
            SDL_RenderClear(renderer);
            ImGui_ImplSDLRenderer2_RenderDrawData(ImGui::GetDrawData(), renderer);
            SDL_RenderPresent(renderer);
        }
    }

    ImGui_ImplSDLRenderer2_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImGui::DestroyContext();
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 0;
}

}
