#include "common/status.h"

#include "common/enum_name.h"

namespace rookie::common {

std::string_view to_string(StatusCode code) noexcept {
    const auto name = enum_name(code);
    return name.empty() ? std::string_view{"Unknown"} : name;
}

}
