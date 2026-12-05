#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "tensor/dtype.h"
#include "tensor/shape.h"

namespace rookie::tensor {

class Tensor {
public:
    explicit Tensor(Shape shape);
    Tensor(Shape shape, std::vector<float> data);

    [[nodiscard]] const Shape& shape() const noexcept {
        return shape_;
    }

    [[nodiscard]] DType dtype() const noexcept {
        return dtype_;
    }

    [[nodiscard]] std::size_t rank() const noexcept {
        return shape_.rank();
    }

    [[nodiscard]] std::int64_t dim(std::size_t index) const {
        return shape_.dim(index);
    }

    [[nodiscard]] std::size_t numel() const noexcept {
        return data_.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return data_.empty();
    }

    [[nodiscard]] bool is_contiguous() const noexcept {
        return true;
    }

    [[nodiscard]] std::size_t stride(std::size_t axis) const {
        assert(axis < rank());
        std::size_t result = 1;
        for (std::size_t index = axis + 1; index < rank(); ++index) {
            result *= static_cast<std::size_t>(shape_.dim(index));
        }
        return result;
    }

    [[nodiscard]] std::span<float> data() noexcept {
        return data_;
    }

    [[nodiscard]] std::span<const float> data() const noexcept {
        return data_;
    }

    [[nodiscard]] float* data_ptr() noexcept {
        return data_.data();
    }

    [[nodiscard]] const float* data_ptr() const noexcept {
        return data_.data();
    }

    void fill(float value) {
        std::fill(data_.begin(), data_.end(), value);
    }

    [[nodiscard]] float& operator[](std::size_t index) {
        assert(index < data_.size());
        return data_[index];
    }

    [[nodiscard]] const float& operator[](std::size_t index) const {
        assert(index < data_.size());
        return data_[index];
    }

    template <typename... Indices>
        requires(sizeof...(Indices) >= 1 && sizeof...(Indices) <= Shape::kMaxRank &&
                 (std::integral<Indices> && ...))
    [[nodiscard]] float& operator()(Indices... indices) {
        return data_[flat_index(std::array<std::size_t, sizeof...(Indices)>{
            static_cast<std::size_t>(indices)...})];
    }

    template <typename... Indices>
        requires(sizeof...(Indices) >= 1 && sizeof...(Indices) <= Shape::kMaxRank &&
                 (std::integral<Indices> && ...))
    [[nodiscard]] const float& operator()(Indices... indices) const {
        return data_[flat_index(std::array<std::size_t, sizeof...(Indices)>{
            static_cast<std::size_t>(indices)...})];
    }

private:
    template <std::size_t N>
    [[nodiscard]] std::size_t flat_index(const std::array<std::size_t, N>& indices) const {
        assert(N == shape_.rank());
        std::size_t offset = 0;
        for (std::size_t axis = 0; axis < N; ++axis) {
            assert(indices[axis] < static_cast<std::size_t>(shape_.dim(axis)));
            offset = offset * static_cast<std::size_t>(shape_.dim(axis)) + indices[axis];
        }
        return offset;
    }

    Shape shape_;
    DType dtype_{kDefaultDType};
    std::vector<float> data_;
};

}
