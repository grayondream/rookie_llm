#pragma once

#include <cassert>
#include <concepts>

namespace rookie::common {

template <typename T>
constexpr T clamp(T value, T low, T high) noexcept {
    assert(low <= high);
    return value < low ? low : (high < value ? high : value);
}

namespace detail {

template <std::floating_point T>
constexpr T absolute(T value) noexcept {
    return value < T{0} ? -value : value;
}

template <std::floating_point T>
constexpr bool is_finite(T value) noexcept {
    return value - value == T{0};
}

}

template <std::floating_point T>
constexpr bool nearly_equal(T lhs, T rhs, T atol, T rtol) noexcept {
    assert(atol >= T{0});
    assert(rtol >= T{0});
    if (lhs == rhs) {
        return true;
    }
    if (!detail::is_finite(lhs) || !detail::is_finite(rhs)) {
        return false;
    }
    const auto difference = detail::absolute(lhs - rhs);
    const auto left = detail::absolute(lhs);
    const auto right = detail::absolute(rhs);
    const auto scale = left > right ? left : right;
    return difference <= atol + rtol * scale;
}

}
