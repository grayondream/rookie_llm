#include "texture.h"

#include <SDL_render.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <utility>

namespace rookie::ui::gui {

ImageTexture::~ImageTexture() {
    clear();
}

ImageTexture::ImageTexture(ImageTexture&& other) noexcept
    : texture_(std::exchange(other.texture_, nullptr)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)) {}

ImageTexture& ImageTexture::operator=(ImageTexture&& other) noexcept {
    if (this != &other) {
        clear();
        texture_ = std::exchange(other.texture_, nullptr);
        width_ = std::exchange(other.width_, 0);
        height_ = std::exchange(other.height_, 0);
    }
    return *this;
}

bool ImageTexture::load(SDL_Renderer* renderer, const std::filesystem::path& path) {
    clear();
    if (renderer == nullptr) {
        return false;
    }
    const cv::Mat bgr = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (bgr.empty()) {
        return false;
    }
    cv::Mat rgba;
    cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);
    if (!rgba.isContinuous()) {
        rgba = rgba.clone();
    }
    SDL_Texture* texture =
        SDL_CreateTexture(renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC,
                          rgba.cols, rgba.rows);
    if (texture == nullptr) {
        return false;
    }
    if (SDL_UpdateTexture(texture, nullptr, rgba.data, rgba.step) != 0) {
        SDL_DestroyTexture(texture);
        return false;
    }
    texture_ = texture;
    width_ = rgba.cols;
    height_ = rgba.rows;
    return true;
}

void ImageTexture::clear() {
    if (texture_ != nullptr) {
        SDL_DestroyTexture(texture_);
        texture_ = nullptr;
    }
    width_ = 0;
    height_ = 0;
}

SDL_Texture* ImageTexture::get() const noexcept {
    return texture_;
}

int ImageTexture::width() const noexcept {
    return width_;
}

int ImageTexture::height() const noexcept {
    return height_;
}

bool ImageTexture::valid() const noexcept {
    return texture_ != nullptr && width_ > 0 && height_ > 0;
}

}
