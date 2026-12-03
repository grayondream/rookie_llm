#pragma once

#include <cstddef>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace rookie::common {

enum class LogLevel {
    kTrace = 0,
    kDebug = 1,
    kInfo = 2,
    kWarn = 3,
    kError = 4,
    kCritical = 5,
    kOff = 6,
};

struct LogConfig {
    LogLevel level{LogLevel::kInfo};
    std::string path{};
    bool console{true};
    std::size_t max_file_size{5 * 1024 * 1024};
    std::size_t max_files{3};
    std::string pattern{"[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [t:%t] %v"};
};

class Logger {
public:
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;
    Logger(Logger&&) = delete;
    Logger& operator=(Logger&&) = delete;

    static Logger& instance();

    void configure(const LogConfig& config);

    void set_level(LogLevel level);

    [[nodiscard]] LogLevel level() const;

    void set_path(std::string_view path);

    [[nodiscard]] std::string path() const;

    void flush();

    [[nodiscard]] bool should_log(LogLevel level) const;

    void log(LogLevel level, std::string_view message);

    template <typename... Args>
    void log(LogLevel level, std::format_string<Args...> fmt, Args&&... args) {
        if (!should_log(level)) {
            return;
        }
        log(level, std::format(fmt, std::forward<Args>(args)...));
    }

    template <typename... Args>
    void trace(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kTrace, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void debug(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kDebug, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void info(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kInfo, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void warn(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kWarn, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void error(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kError, fmt, std::forward<Args>(args)...);
    }
    template <typename... Args>
    void critical(std::format_string<Args...> fmt, Args&&... args) {
        log(LogLevel::kCritical, fmt, std::forward<Args>(args)...);
    }

    void trace(std::string_view message) { log(LogLevel::kTrace, message); }
    void debug(std::string_view message) { log(LogLevel::kDebug, message); }
    void info(std::string_view message) { log(LogLevel::kInfo, message); }
    void warn(std::string_view message) { log(LogLevel::kWarn, message); }
    void error(std::string_view message) { log(LogLevel::kError, message); }
    void critical(std::string_view message) { log(LogLevel::kCritical, message); }

private:
    Logger();
    ~Logger();

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::string_view to_string(LogLevel level);

[[nodiscard]] bool parse_log_level(std::string_view name, LogLevel& out) noexcept;

}

#define RLOGT(...) ::rookie::common::Logger::instance().trace(__VA_ARGS__)
#define RLOGD(...) ::rookie::common::Logger::instance().debug(__VA_ARGS__)
#define RLOGI(...) ::rookie::common::Logger::instance().info(__VA_ARGS__)
#define RLOGW(...) ::rookie::common::Logger::instance().warn(__VA_ARGS__)
#define RLOGE(...) ::rookie::common::Logger::instance().error(__VA_ARGS__)
#define RLOGC(...) ::rookie::common::Logger::instance().critical(__VA_ARGS__)
