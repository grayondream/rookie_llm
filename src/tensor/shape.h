#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>

namespace rookie::tensor {

class Shape {
public:
    static constexpr std::size_t kMaxRank = 4;

    Shape(std::initializer_list<std::int64_t> dims) {
        assign(dims.begin(), dims.size());
    }

    explicit Shape(std::span<const std::int64_t> dims) {
        assign(dims.data(), dims.size());
    }

    [[nodiscard]] std::size_t rank() const noexcept {
        return rank_;
    }

    [[nodiscard]] std::int64_t dim(std::size_t index) const {
        assert(index < rank_);
        return dims_[index];
    }

    [[nodiscard]] std::int64_t operator[](std::size_t index) const {
        assert(index < rank_);
        return dims_[index];
    }

    [[nodiscard]] std::int64_t numel() const noexcept {
        std::int64_t result = 1;
        for (std::size_t index = 0; index < rank_; ++index) {
            result *= dims_[index];
        }
        return result;
    }

    [[nodiscard]] std::span<const std::int64_t> dims() const noexcept {
        return std::span<const std::int64_t>(dims_.data(), rank_);
    }

    [[nodiscard]] bool operator==(const Shape& other) const noexcept {
        if (rank_ != other.rank_) {
            return false;
        }
        for (std::size_t index = 0; index < rank_; ++index) {
            if (dims_[index] != other.dims_[index]) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] std::string to_string() const {
        std::string result = "[";
        for (std::size_t index = 0; index < rank_; ++index) {
            if (index != 0) {
                result += ", ";
            }
            result += std::to_string(dims_[index]);
        }
        result += "]";
        return result;
    }

private:
    void assign(const std::int64_t* dims, std::size_t size) {
        assert(size >= 1);
        assert(size <= kMaxRank);
        rank_ = size <= kMaxRank ? size : kMaxRank;
        for (std::size_t index = 0; index < rank_; ++index) {
            assert(dims[index] >= 0);
            dims_[index] = dims[index];
        }
    }

    std::array<std::int64_t, kMaxRank> dims_{};
    std::size_t rank_{0};
};

}
