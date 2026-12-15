#include "file_browser.h"

#include <algorithm>
#include <cctype>
#include <system_error>
#include <utility>
#include <vector>

#include "imgui.h"

namespace rookie::ui::gui {

namespace {

struct BrowserEntry {
    std::filesystem::path path;
    std::string name;
    bool directory{false};
};

std::string lower_extension(const std::filesystem::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension;
}

bool is_image_file(const std::filesystem::path& path) {
    const std::string extension = lower_extension(path);
    return extension == ".png" || extension == ".jpg" || extension == ".jpeg" ||
           extension == ".bmp" || extension == ".tif" || extension == ".tiff" ||
           extension == ".webp";
}

bool is_model_weight_file(const std::filesystem::path& path) {
    return lower_extension(path) == ".rkweight";
}

bool matches_filter(const std::filesystem::path& path, FileFilter filter) {
    if (filter == FileFilter::Images) {
        return is_image_file(path);
    }
    return is_model_weight_file(path);
}

}

void FileBrowser::open(const std::string& initial_path, FileFilter filter) {
    std::error_code error;
    const std::filesystem::path initial{initial_path};
    filter_ = filter;
    directory_.clear();
    selected_entry_.clear();
    error_.clear();
    if (!initial.empty()) {
        if (std::filesystem::is_regular_file(initial, error)) {
            directory_ = initial.parent_path();
            selected_entry_ = initial;
        } else if (std::filesystem::is_directory(initial, error)) {
            directory_ = initial;
        } else {
            const std::filesystem::path parent = initial.parent_path();
            if (!parent.empty() && std::filesystem::is_directory(parent, error)) {
                directory_ = parent;
            }
            selected_entry_ = initial;
        }
    }
    if (directory_.empty()) {
        const char* default_directory =
            filter_ == FileFilter::Images ? "res/imgs" : "res/models";
        if (std::filesystem::is_directory(default_directory, error)) {
            directory_ = default_directory;
        } else {
            directory_ = std::filesystem::current_path(error);
        }
    }
    open_requested_ = true;
    active_ = true;
}

bool FileBrowser::is_open() const noexcept {
    return active_;
}

void FileBrowser::navigate(const std::filesystem::path& directory) {
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) {
        error_ = "无法打开目录: " + directory.string();
        return;
    }
    directory_ = directory;
    selected_entry_.clear();
    error_.clear();
}

bool FileBrowser::draw(std::string& selected_path) {
    const char* popup_id =
        filter_ == FileFilter::Images ? "选择输入图像" : "选择模型权重";
    if (open_requested_) {
        ImGui::OpenPopup(popup_id);
        open_requested_ = false;
    }
    bool chosen = false;
    std::string chosen_path;
    if (ImGui::BeginPopupModal(popup_id, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        active_ = true;
        ImGui::TextUnformatted(("当前目录: " + directory_.string()).c_str());
        if (ImGui::Button("上一级")) {
            if (directory_.has_parent_path() && directory_ != directory_.root_path()) {
                navigate(directory_.parent_path());
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("刷新")) {
            error_.clear();
        }
        ImGui::SameLine();
        ImGui::TextDisabled(filter_ == FileFilter::Images
                                ? "双击目录进入，双击图片选择"
                                : "双击目录进入，双击 .rkweight 选择");

        std::vector<BrowserEntry> entries;
        std::error_code error;
        std::filesystem::directory_iterator iterator{directory_, error};
        if (!error) {
            for (const std::filesystem::directory_entry& entry : iterator) {
                std::error_code entry_error;
                const bool is_directory = entry.is_directory(entry_error);
                if (!is_directory && !entry.is_regular_file(entry_error)) {
                    continue;
                }
                if (!is_directory && !matches_filter(entry.path(), filter_)) {
                    continue;
                }
                entries.push_back(
                    BrowserEntry{entry.path(), entry.path().filename().string(), is_directory});
            }
        } else {
            error_ = "读取目录失败: " + error.message();
        }
        std::sort(entries.begin(), entries.end(),
                  [](const BrowserEntry& left, const BrowserEntry& right) {
                      if (left.directory != right.directory) {
                          return left.directory > right.directory;
                      }
                      return left.name < right.name;
                  });

        std::filesystem::path next_directory;
        ImGui::BeginChild("##file_list", ImVec2(600.0F, 320.0F), true);
        if (entries.empty()) {
            ImGui::TextDisabled(filter_ == FileFilter::Images ? "目录中没有可选图片"
                                                              : "目录中没有 .rkweight 文件");
        }
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const BrowserEntry& entry = entries[index];
            ImGui::PushID(static_cast<int>(index));
            const bool selected = selected_entry_ == entry.path;
            std::string label = entry.directory ? "[目录] " + entry.name : entry.name;
            if (ImGui::Selectable(label.c_str(), selected,
                                  ImGuiSelectableFlags_AllowDoubleClick)) {
                selected_entry_ = entry.path;
                if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    if (entry.directory) {
                        next_directory = entry.path;
                    } else {
                        chosen_path = entry.path.string();
                        chosen = true;
                        ImGui::CloseCurrentPopup();
                    }
                }
            }
            ImGui::PopID();
            if (chosen) {
                break;
            }
        }
        ImGui::EndChild();

        if (!next_directory.empty()) {
            navigate(next_directory);
        }
        if (!error_.empty()) {
            ImGui::TextColored(ImVec4(1.0F, 0.45F, 0.45F, 1.0F), "%s", error_.c_str());
        }
        if (!selected_entry_.empty()) {
            ImGui::TextUnformatted(selected_entry_.string().c_str());
        }
        const bool entry_is_file =
            !selected_entry_.empty() &&
            !std::filesystem::is_directory(selected_entry_, error);
        ImGui::BeginDisabled(!entry_is_file);
        if (ImGui::Button("选择") && entry_is_file) {
            chosen_path = selected_entry_.string();
            chosen = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("取消") || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            ImGui::CloseCurrentPopup();
            chosen = false;
        }
        ImGui::EndPopup();
    } else {
        active_ = false;
    }
    if (chosen) {
        selected_path = std::move(chosen_path);
        active_ = false;
    }
    return chosen;
}

}
