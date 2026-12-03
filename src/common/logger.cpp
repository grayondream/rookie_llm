#include "common/logger.h"

#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <array>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "common/enum_name.h"

namespace rookie::common {
namespace {

constexpr spdlog::level::level_enum to_spdlog_level(LogLevel level) noexcept {
    switch (level) {
        case LogLevel::kTrace:
            return spdlog::level::trace;
        case LogLevel::kDebug:
            return spdlog::level::debug;
        case LogLevel::kInfo:
            return spdlog::level::info;
        case LogLevel::kWarn:
            return spdlog::level::warn;
        case LogLevel::kError:
            return spdlog::level::err;
        case LogLevel::kCritical:
            return spdlog::level::critical;
        case LogLevel::kOff:
            return spdlog::level::off;
    }
    return spdlog::level::info;
}

std::string normalize_log_path(std::string_view raw) {
    if (raw.empty()) {
        return {};
    }

    std::filesystem::path path(raw);
    bool is_directory = raw.back() == '/' || raw.back() == '\\';

    if (!is_directory) {
        std::error_code error;
        is_directory = std::filesystem::is_directory(path, error);
    }

    if (is_directory) {
        path /= "rookie.log";
    }
    return path.string();
}

std::shared_ptr<spdlog::logger> make_logger(const LogConfig& config) {
    std::vector<spdlog::sink_ptr> sinks;
    sinks.reserve(2);

    if (config.console) {
        sinks.push_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
    }
    if (!config.path.empty()) {
        sinks.push_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
            config.path, config.max_file_size, config.max_files));
    }
    if (sinks.empty()) {
        sinks.push_back(std::make_shared<spdlog::sinks::null_sink_mt>());
    }

    auto logger = std::make_shared<spdlog::logger>("rookie", sinks.begin(), sinks.end());
    logger->set_pattern(config.pattern);
    logger->set_level(to_spdlog_level(config.level));
    logger->flush_on(spdlog::level::warn);
    return logger;
}

constexpr bool equals_ignore_case(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        const auto left = static_cast<unsigned char>(lhs[index]);
        const auto right = static_cast<unsigned char>(rhs[index]);
        if (std::tolower(left) != std::tolower(right)) {
            return false;
        }
    }
    return true;
}

struct LowercaseEnumName {
    std::array<char, 32> data{};
    std::size_t size{0};

    [[nodiscard]] constexpr std::string_view view() const noexcept {
        return {data.data(), size};
    }
};

constexpr char ascii_lower(char value) noexcept {
    return value >= 'A' && value <= 'Z' ? static_cast<char>(value - 'A' + 'a') : value;
}

consteval LowercaseEnumName make_log_level_name(std::size_t index) {
    LowercaseEnumName result;
    auto name = enum_name(static_cast<LogLevel>(index));
    if (name.size() > 1 && name.front() == 'k') {
        name.remove_prefix(1);
    }
    for (char character : name) {
        result.data[result.size++] = ascii_lower(character);
    }
    return result;
}

template <std::size_t... Indices>
consteval auto make_log_level_names(std::index_sequence<Indices...>) {
    return std::array<LowercaseEnumName, sizeof...(Indices)>{make_log_level_name(Indices)...};
}

constexpr auto kLogLevelNames =
    make_log_level_names(std::make_index_sequence<kEnumCount<LogLevel>>{});

}

struct Logger::Impl {
    mutable std::mutex mutex;
    LogConfig config;
    std::shared_ptr<spdlog::logger> logger;
};

Logger& Logger::instance() {
    static Logger logger;
    return logger;
}

Logger::Logger() : impl_(std::make_unique<Impl>()) {
    configure(LogConfig{});
}

Logger::~Logger() {
    try {
        flush();
    } catch (...) {
    }
}

void Logger::configure(const LogConfig& config) {
    LogConfig normalized = config;

    try {
        if (!normalized.path.empty()) {
            normalized.path = normalize_log_path(normalized.path);
            const auto parent = std::filesystem::path(normalized.path).parent_path();
            if (!parent.empty()) {
                std::filesystem::create_directories(parent);
            }
        }

        auto logger = make_logger(normalized);

        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->logger = std::move(logger);
        impl_->config = std::move(normalized);
    } catch (const std::exception& error) {
        throw std::runtime_error("failed to configure logger: " + std::string(error.what()));
    }
}

void Logger::set_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->config.level = level;
    impl_->logger->set_level(to_spdlog_level(level));
}

LogLevel Logger::level() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->config.level;
}

void Logger::set_path(std::string_view path) {
    LogConfig next;
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        next = impl_->config;
    }
    next.path = std::string(path);
    configure(next);
}

std::string Logger::path() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->config.path;
}

void Logger::flush() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->logger->flush();
}

bool Logger::should_log(LogLevel level) const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->config.level != LogLevel::kOff && level >= impl_->config.level;
}

void Logger::log(LogLevel level, std::string_view message) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->config.level == LogLevel::kOff || level < impl_->config.level) {
        return;
    }
    impl_->logger->log(to_spdlog_level(level), message);
}

std::string_view to_string(LogLevel level) {
    const auto index = static_cast<std::size_t>(level);
    if (index >= kLogLevelNames.size()) {
        return "info";
    }
    return kLogLevelNames[index].view();
}

bool parse_log_level(std::string_view name, LogLevel& out) noexcept {
    for (std::size_t index = 0; index < kLogLevelNames.size(); ++index) {
        if (equals_ignore_case(name, kLogLevelNames[index].view())) {
            out = static_cast<LogLevel>(index);
            return true;
        }
    }
    if (equals_ignore_case(name, "warning")) {
        out = LogLevel::kWarn;
        return true;
    }
    if (equals_ignore_case(name, "err")) {
        out = LogLevel::kError;
        return true;
    }
    return false;
}

}
