#pragma once

#include <cstddef>
#include <string_view>

#include "common/enum_name.h"

namespace rookie::tensor {

enum class DType {
    Float32,
    BFloat16,
    Float16,
    Int32,
    Int64,
    UInt8,
};

inline constexpr DType kDefaultDType = DType::Float32;

[[nodiscard]] inline std::string_view to_string(DType dtype) noexcept {
    const auto name = common::enum_name(dtype);
    return name.empty() ? std::string_view{"Unknown"} : name;
}

[[nodiscard]] constexpr std::size_t dtype_size(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32:
            return 4;
        case DType::BFloat16:
            return 2;
        case DType::Float16:
            return 2;
        case DType::Int32:
            return 4;
        case DType::Int64:
            return 8;
        case DType::UInt8:
            return 1;
    }
    return 0;
}

[[nodiscard]] constexpr bool is_floating_point(DType dtype) noexcept {
    switch (dtype) {
        case DType::Float32:
        case DType::BFloat16:
        case DType::Float16:
            return true;
        case DType::Int32:
        case DType::Int64:
        case DType::UInt8:
            return false;
    }
    return false;
}

[[nodiscard]] constexpr bool is_integral(DType dtype) noexcept {
    switch (dtype) {
        case DType::Int32:
        case DType::Int64:
        case DType::UInt8:
            return true;
        case DType::Float32:
        case DType::BFloat16:
        case DType::Float16:
            return false;
    }
    return false;
}

}
