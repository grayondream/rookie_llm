#pragma once

#include <array>
#include <cstddef>
#include <string_view>
#include <utility>

namespace rookie::common {

namespace detail {

template <typename E, E Value>
consteval std::string_view enum_probe_signature() {
#if defined(_MSC_VER)
    return __FUNCSIG__;
#else
    return __PRETTY_FUNCTION__;
#endif
}

template <typename E, E Value>
consteval std::string_view enumerator_name() {
    constexpr std::string_view signature = enum_probe_signature<E, Value>();
    std::size_t begin = std::string_view::npos;
    std::size_t end = std::string_view::npos;

    if (const auto marker = signature.find("Value = "); marker != std::string_view::npos) {
        begin = marker + 8;
        end = signature.find_first_of(";]", begin);
    } else if (const auto marker = signature.find("enum_probe_signature<");
               marker != std::string_view::npos) {
        end = signature.find('(', marker);
        const auto comma = signature.rfind(',', end);
        if (comma != std::string_view::npos) {
            begin = comma + 1;
        }
    }

    if (begin == std::string_view::npos || end == std::string_view::npos || begin >= end) {
        return {};
    }

    const auto value = signature.substr(begin, end - begin);
    if (value.find('(') != std::string_view::npos || value.find(')') != std::string_view::npos) {
        return {};
    }

    const auto scope = value.rfind("::");
    return scope == std::string_view::npos ? value : value.substr(scope + 2);
}

template <typename E, std::size_t Index>
consteval std::size_t count_enumerators() {
    if constexpr (Index >= 256) {
        return Index;
    } else {
        if (enumerator_name<E, static_cast<E>(Index)>().empty()) {
            return Index;
        }
        return count_enumerators<E, Index + 1>();
    }
}

template <typename E, std::size_t... Indices>
consteval auto make_enum_names(std::index_sequence<Indices...>) {
    return std::array<std::string_view, sizeof...(Indices)>{
        enumerator_name<E, static_cast<E>(Indices)>()...};
}

}

template <typename E>
inline constexpr std::size_t kEnumCount = detail::count_enumerators<E, 0>();

template <typename E>
inline constexpr auto kEnumNames =
    detail::make_enum_names<E>(std::make_index_sequence<kEnumCount<E>>{});

template <typename E>
constexpr std::string_view enum_name(E value) noexcept {
    const auto index = static_cast<std::size_t>(value);
    if (index >= kEnumCount<E>) {
        return {};
    }
    return kEnumNames<E>[index];
}

template <typename E>
constexpr bool parse_enum(std::string_view name, E& out) noexcept {
    for (std::size_t index = 0; index < kEnumCount<E>; ++index) {
        if (kEnumNames<E>[index] == name) {
            out = static_cast<E>(index);
            return true;
        }
    }
    return false;
}

}
