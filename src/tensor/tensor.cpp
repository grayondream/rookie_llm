#include "tensor/tensor.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace rookie::tensor {
namespace {

std::size_t element_count(const Shape& shape) {
    const std::int64_t count = shape.numel();
    assert(count >= 0);
    return static_cast<std::size_t>(count);
}

}

Tensor::Tensor(Shape shape) : shape_(std::move(shape)), data_(element_count(shape_)) {
    assert(shape_.rank() >= 1);
    assert(shape_.rank() <= Shape::kMaxRank);
}

Tensor::Tensor(Shape shape, std::vector<float> data)
    : shape_(std::move(shape)), data_(std::move(data)) {
    assert(shape_.rank() >= 1);
    assert(shape_.rank() <= Shape::kMaxRank);
    assert(data_.size() == element_count(shape_));
}

}
