#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

#include "common/status.h"
#include "io/model_loader.h"

namespace {

using rookie::common::StatusCode;

std::filesystem::path temp_path(std::string_view name) {
    return std::filesystem::temp_directory_path() /
           ("rookie_upernet_loader_" + std::string(name));
}

void write_u32(std::ofstream& out, std::uint32_t value) {
    char bytes[4];
    for (int index = 0; index < 4; ++index) {
        bytes[index] = static_cast<char>((value >> (8 * index)) & 0xFFU);
    }
    out.write(bytes, 4);
}

TEST(ModelLoaderTest, UperNetReportsMissingPatchWeight) {
    const std::filesystem::path path = temp_path("empty.rkweight");
    {
        std::ofstream out{path, std::ios::binary};
        out.write("RKIW", 4);
        write_u32(out, 1);
        write_u32(out, 0);
        write_u32(out, 0);
    }

    const auto result = rookie::io::load_upernet(path.string());
    std::filesystem::remove(path);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code, StatusCode::NotFound);
    EXPECT_NE(result.status().message.find("backbone.embeddings.patch_embeddings.weight"),
              std::string::npos);
}

}
