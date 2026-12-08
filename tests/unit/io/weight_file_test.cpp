#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "io/weight_file.h"

namespace {

using rookie::common::StatusCode;
using rookie::io::WeightFile;
using rookie::tensor::Shape;

std::filesystem::path temp_path(std::string_view name) {
    static std::atomic<int> counter{0};
    return std::filesystem::temp_directory_path() /
           ("rookie_weight_file_" + std::to_string(counter.fetch_add(1)) + "_" +
            std::string(name));
}

void write_u32(std::ofstream& out, std::uint32_t value) {
    char bytes[4];
    for (int index = 0; index < 4; ++index) {
        bytes[index] = static_cast<char>((value >> (8 * index)) & 0xFFU);
    }
    out.write(bytes, 4);
}

void write_i64(std::ofstream& out, std::int64_t value) {
    const auto bits = static_cast<std::uint64_t>(value);
    char bytes[8];
    for (int index = 0; index < 8; ++index) {
        bytes[index] = static_cast<char>((bits >> (8 * index)) & 0xFFU);
    }
    out.write(bytes, 8);
}

void write_f32(std::ofstream& out, float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    write_u32(out, bits);
}

void write_header(std::ofstream& out, std::uint32_t tensor_count) {
    out.write("RKIW", 4);
    write_u32(out, 1);
    write_u32(out, 0);
    write_u32(out, tensor_count);
}

void write_tensor(std::ofstream& out, std::string_view name,
                  const std::vector<std::int64_t>& dims, const std::vector<float>& data) {
    write_u32(out, static_cast<std::uint32_t>(name.size()));
    out.write(name.data(), static_cast<std::streamsize>(name.size()));
    write_u32(out, static_cast<std::uint32_t>(dims.size()));
    for (const std::int64_t dim : dims) {
        write_i64(out, dim);
    }
    for (const float value : data) {
        write_f32(out, value);
    }
}

TEST(WeightFileTest, LoadsNamedTensors) {
    const std::filesystem::path path = temp_path("valid.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        write_header(out, 2);
        write_tensor(out, "a", {2, 2}, {1.0F, 2.0F, 3.0F, 4.0F});
        write_tensor(out, "b", {3}, {5.0F, 6.0F, 7.0F});
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_TRUE(result.ok()) << result.status().message;
    const WeightFile& file = result.value();
    EXPECT_EQ(file.size(), 2U);
    const auto* a = file.find("a");
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->shape(), (Shape{2, 2}));
    EXPECT_FLOAT_EQ((*a)(0, 0), 1.0F);
    EXPECT_FLOAT_EQ((*a)(1, 1), 4.0F);
    const auto* b = file.find("b");
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->shape(), (Shape{3}));
    EXPECT_FLOAT_EQ((*b)(2), 7.0F);
    EXPECT_EQ(file.find("missing"), nullptr);
}

TEST(WeightFileTest, RejectsBadMagic) {
    const std::filesystem::path path = temp_path("bad_magic.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        out.write("XXXX", 4);
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::IoError);
}

TEST(WeightFileTest, RejectsUnsupportedVersion) {
    const std::filesystem::path path = temp_path("bad_version.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        out.write("RKIW", 4);
        write_u32(out, 2);
        write_u32(out, 0);
        write_u32(out, 0);
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::IoError);
}

TEST(WeightFileTest, RejectsTruncatedTensorData) {
    const std::filesystem::path path = temp_path("truncated.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        write_header(out, 1);
        write_u32(out, 1);
        out.write("x", 1);
        write_u32(out, 4);
        write_i64(out, 1);
        write_i64(out, 1);
        write_i64(out, 1);
        write_i64(out, 1);
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::IoError);
}

TEST(WeightFileTest, RejectsHugeTensorBeforeAllocation) {
    const std::filesystem::path path = temp_path("huge.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        write_header(out, 1);
        write_u32(out, 1);
        out.write("x", 1);
        write_u32(out, 4);
        write_i64(out, 1000000000);
        write_i64(out, 1000000000);
        write_i64(out, 1);
        write_i64(out, 1);
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::IoError);
}

TEST(WeightFileTest, RejectsRankAboveFour) {
    const std::filesystem::path path = temp_path("rank5.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        write_header(out, 1);
        write_u32(out, 1);
        out.write("x", 1);
        write_u32(out, 5);
        for (int index = 0; index < 5; ++index) {
            write_i64(out, 1);
        }
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
}

TEST(WeightFileTest, RejectsDuplicateTensorName) {
    const std::filesystem::path path = temp_path("duplicate.rkiw");
    {
        std::ofstream out{path, std::ios::binary};
        write_header(out, 2);
        write_tensor(out, "x", {1}, {1.0F});
        write_tensor(out, "x", {1}, {2.0F});
    }

    const auto result = WeightFile::load(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::IoError);
}

TEST(WeightFileTest, MissingFileReturnsNotFound) {
    const std::filesystem::path path = temp_path("missing.rkiw");
    std::filesystem::remove(path);

    const auto result = WeightFile::load(path.string());

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::NotFound);
}

}
