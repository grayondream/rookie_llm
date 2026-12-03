#pragma once

#include <string>
#include <string_view>
#include <utility>

namespace rookie::common {

enum class StatusCode {
    Ok,
    InvalidArgument,
    OutOfRange,
    ShapeMismatch,
    Unsupported,
    IoError,
    NotFound,
    NotImplemented,
    Internal,
};

struct Status {
    StatusCode code{StatusCode::Ok};
    std::string message{};

    [[nodiscard]] bool ok() const noexcept {
        return code == StatusCode::Ok;
    }

    static Status success() {
        return {};
    }

    static Status error(StatusCode code, std::string message) {
        return Status{code, std::move(message)};
    }
};

[[nodiscard]] std::string_view to_string(StatusCode code) noexcept;

}
