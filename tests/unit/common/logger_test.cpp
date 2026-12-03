#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

#include "common/logger.h"

namespace {

using rookie::common::LogConfig;
using rookie::common::LogLevel;
using rookie::common::Logger;
using rookie::common::parse_log_level;
using rookie::common::to_string;

std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

class LoggerTest : public ::testing::Test {
protected:
    void SetUp() override {
        static std::atomic<unsigned> counter{0};
        const auto id = counter.fetch_add(1);
        dir_ = std::filesystem::temp_directory_path() /
               ("rookie_logger_test_" + std::to_string(id));

        std::error_code error;
        std::filesystem::remove_all(dir_, error);
        ASSERT_TRUE(std::filesystem::create_directories(dir_));
    }

    void TearDown() override {
        Logger::instance().configure(
            LogConfig{.level = LogLevel::kInfo, .path = "", .console = false});

        std::error_code error;
        std::filesystem::remove_all(dir_, error);
    }

    [[nodiscard]] std::filesystem::path log_file(std::string_view name = "rookie.log") const {
        return dir_ / name;
    }

    std::filesystem::path dir_;
};

TEST_F(LoggerTest, DefaultConfigUsesInfoAndConsole) {
    Logger::instance().configure(LogConfig{});

    EXPECT_EQ(Logger::instance().level(), LogLevel::kInfo);
    EXPECT_TRUE(Logger::instance().path().empty());
}

TEST_F(LoggerTest, SetLevelUpdatesThreshold) {
    Logger& logger = Logger::instance();
    logger.configure(LogConfig{.level = LogLevel::kInfo, .path = "", .console = false});

    logger.set_level(LogLevel::kDebug);

    EXPECT_EQ(logger.level(), LogLevel::kDebug);
    EXPECT_TRUE(logger.should_log(LogLevel::kDebug));
    EXPECT_FALSE(logger.should_log(LogLevel::kTrace));
}

TEST_F(LoggerTest, FileSinkWritesFormattedMessages) {
    Logger& logger = Logger::instance();
    const auto file = log_file();
    logger.configure(
        LogConfig{.level = LogLevel::kDebug, .path = file.string(), .console = false});

    logger.info("tensor shape {}", "[1, 3, 224, 224]");
    logger.flush();

    const auto text = read_text(file);
    EXPECT_NE(text.find("tensor shape [1, 3, 224, 224]"), std::string::npos);
    EXPECT_NE(text.find("[info]"), std::string::npos);
}

TEST_F(LoggerTest, LevelFiltersLowerSeverity) {
    Logger& logger = Logger::instance();
    const auto file = log_file();
    logger.configure(
        LogConfig{.level = LogLevel::kWarn, .path = file.string(), .console = false});

    logger.debug("debug-message");
    logger.info("info-message");
    logger.warn("warn-message");
    logger.error("error-message");
    logger.flush();

    const auto text = read_text(file);
    EXPECT_EQ(text.find("debug-message"), std::string::npos);
    EXPECT_EQ(text.find("info-message"), std::string::npos);
    EXPECT_NE(text.find("warn-message"), std::string::npos);
    EXPECT_NE(text.find("error-message"), std::string::npos);
}

TEST_F(LoggerTest, SetPathRedirectsToNewFile) {
    Logger& logger = Logger::instance();
    const auto first = log_file("first.log");
    const auto second = log_file("second.log");

    logger.configure(
        LogConfig{.level = LogLevel::kInfo, .path = first.string(), .console = false});
    logger.info("first-message");
    logger.flush();

    logger.set_path(second.string());
    EXPECT_EQ(logger.path(), second.string());
    logger.info("second-message");
    logger.flush();

    const auto first_text = read_text(first);
    const auto second_text = read_text(second);
    EXPECT_NE(first_text.find("first-message"), std::string::npos);
    EXPECT_EQ(first_text.find("second-message"), std::string::npos);
    EXPECT_NE(second_text.find("second-message"), std::string::npos);
    EXPECT_EQ(second_text.find("first-message"), std::string::npos);
}

TEST_F(LoggerTest, EmptyPathDisablesFileOutput) {
    Logger& logger = Logger::instance();
    logger.configure(
        LogConfig{.level = LogLevel::kInfo, .path = log_file().string(), .console = false});

    logger.set_path("");

    EXPECT_TRUE(logger.path().empty());
    EXPECT_NO_THROW(logger.info("no-file-message"));
    EXPECT_NO_THROW(logger.flush());
}

TEST_F(LoggerTest, DirectoryPathAppendsDefaultFile) {
    Logger& logger = Logger::instance();
    logger.configure(
        LogConfig{.level = LogLevel::kInfo, .path = dir_.string(), .console = false});

    EXPECT_EQ(logger.path(), log_file().string());

    logger.info("directory-message");
    logger.flush();

    ASSERT_TRUE(std::filesystem::exists(log_file()));
    EXPECT_NE(read_text(log_file()).find("directory-message"), std::string::npos);
}

TEST_F(LoggerTest, TrailingSeparatorIsTreatedAsDirectory) {
    Logger& logger = Logger::instance();
    const auto nested = dir_ / "nested";
    logger.configure(LogConfig{.level = LogLevel::kInfo,
                               .path = nested.string() + "/",
                               .console = false});

    EXPECT_EQ(logger.path(), (nested / "rookie.log").string());

    logger.info("nested-message");
    logger.flush();

    ASSERT_TRUE(std::filesystem::exists(nested / "rookie.log"));
    EXPECT_NE(read_text(nested / "rookie.log").find("nested-message"),
              std::string::npos);
}

TEST_F(LoggerTest, OffSuppressesAllMessages) {
    Logger& logger = Logger::instance();
    const auto file = log_file();
    logger.configure(
        LogConfig{.level = LogLevel::kOff, .path = file.string(), .console = false});

    logger.error("error-message");
    logger.critical("critical-message");
    logger.flush();

    EXPECT_TRUE(read_text(file).empty());
}

TEST_F(LoggerTest, ParseAndFormatLevelNames) {
    LogLevel level = LogLevel::kInfo;

    EXPECT_TRUE(parse_log_level("warn", level));
    EXPECT_EQ(level, LogLevel::kWarn);

    EXPECT_TRUE(parse_log_level("WARNING", level));
    EXPECT_EQ(level, LogLevel::kWarn);

    EXPECT_TRUE(parse_log_level("ERR", level));
    EXPECT_EQ(level, LogLevel::kError);

    EXPECT_FALSE(parse_log_level("verbose", level));
    EXPECT_EQ(level, LogLevel::kError);

    EXPECT_EQ(to_string(LogLevel::kTrace), "trace");
    EXPECT_EQ(to_string(LogLevel::kCritical), "critical");
    EXPECT_EQ(to_string(LogLevel::kOff), "off");
}

TEST_F(LoggerTest, MacrosRouteToConfiguredSink) {
    Logger& logger = Logger::instance();
    const auto file = log_file();
    logger.configure(
        LogConfig{.level = LogLevel::kInfo, .path = file.string(), .console = false});

    RLOGI("macro-info {}", 42);
    RLOGW("macro-warn");
    RLOGE("macro-error {}", "ctx");
    RLOGD("macro-debug");
    RLOGT("macro-trace");
    RLOGC("macro-critical");
    logger.flush();

    const auto text = read_text(file);
    EXPECT_NE(text.find("macro-info 42"), std::string::npos);
    EXPECT_NE(text.find("macro-warn"), std::string::npos);
    EXPECT_NE(text.find("macro-error ctx"), std::string::npos);
    EXPECT_NE(text.find("macro-critical"), std::string::npos);
    EXPECT_EQ(text.find("macro-debug"), std::string::npos);
    EXPECT_EQ(text.find("macro-trace"), std::string::npos);
}

TEST_F(LoggerTest, MacrosRespectOffLevel) {
    Logger& logger = Logger::instance();
    const auto file = log_file();
    logger.configure(
        LogConfig{.level = LogLevel::kOff, .path = file.string(), .console = false});

    RLOGI("off-info");
    RLOGW("off-warn");
    RLOGE("off-error");
    logger.flush();

    EXPECT_TRUE(read_text(file).empty());
}

}
