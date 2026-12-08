#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>

#include "common/result.h"
#include "tensor/tensor.h"

namespace rookie::io {

class WeightFile {
public:
    static common::Result<WeightFile> load(const std::string& path);

    [[nodiscard]] const tensor::Tensor* find(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;

private:
    explicit WeightFile(std::unordered_map<std::string, tensor::Tensor> tensors);

    std::unordered_map<std::string, tensor::Tensor> tensors_;
};

}
