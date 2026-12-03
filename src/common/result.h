#pragma once

#include <cassert>
#include <optional>
#include <utility>

#include "common/status.h"

namespace rookie::common {

template <typename T>
class [[nodiscard]] Result {
public:
    Result(T value) : value_(std::move(value)) {}

    Result(Status status) : status_(std::move(status)) {
        assert(!status_.ok());
    }

    [[nodiscard]] bool ok() const noexcept {
        return value_.has_value();
    }

    [[nodiscard]] const T& value() const& {
        assert(ok());
        return *value_;
    }

    [[nodiscard]] T& value() & {
        assert(ok());
        return *value_;
    }

    [[nodiscard]] T&& value() && {
        assert(ok());
        return std::move(*value_);
    }

    [[nodiscard]] const Status& status() const& {
        return status_;
    }

private:
    std::optional<T> value_;
    Status status_;
};

}
