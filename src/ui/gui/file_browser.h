#pragma once

#include <filesystem>
#include <string>

namespace rookie::ui::gui {

class FileBrowser {
public:
    void open(const std::string& initial_path);
    [[nodiscard]] bool is_open() const noexcept;
    bool draw(std::string& selected_path);

private:
    void navigate(const std::filesystem::path& directory);

    bool open_requested_{false};
    bool active_{false};
    std::filesystem::path directory_;
    std::filesystem::path selected_entry_;
    std::string error_;
};

}
