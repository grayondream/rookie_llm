#pragma once

#include <filesystem>

struct SDL_Renderer;
struct SDL_Texture;

namespace rookie::ui::gui {

class ImageTexture {
public:
    ImageTexture() = default;
    ~ImageTexture();
    ImageTexture(const ImageTexture&) = delete;
    ImageTexture& operator=(const ImageTexture&) = delete;
    ImageTexture(ImageTexture&& other) noexcept;
    ImageTexture& operator=(ImageTexture&& other) noexcept;

    bool load(SDL_Renderer* renderer, const std::filesystem::path& path);
    void clear();
    [[nodiscard]] SDL_Texture* get() const noexcept;
    [[nodiscard]] int width() const noexcept;
    [[nodiscard]] int height() const noexcept;
    [[nodiscard]] bool valid() const noexcept;

private:
    SDL_Texture* texture_{nullptr};
    int width_{0};
    int height_{0};
};

}
