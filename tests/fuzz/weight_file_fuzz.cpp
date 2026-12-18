#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include <unistd.h>

#include "fuzztest/fuzztest.h"
#include "io/weight_file.h"

namespace {

std::filesystem::path fuzz_weight_path() {
    return std::filesystem::temp_directory_path() /
           ("rookie_weight_fuzz_" +
            std::to_string(static_cast<long long>(::getpid())) + ".rkweight");
}

void LoadWeightFileNeverCrashes(const std::string& bytes) {
    const std::filesystem::path path = fuzz_weight_path();
    {
        std::ofstream output{path, std::ios::binary | std::ios::trunc};
        if (!output) {
            return;
        }
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    const auto result = rookie::io::WeightFile::load(path.string());
    std::error_code error;
    std::filesystem::remove(path, error);
    if (result.ok()) {
        EXPECT_GE(bytes.size(), 16U);
        EXPECT_EQ(bytes.compare(0U, 4U, "RKIW"), 0);
    } else {
        EXPECT_FALSE(result.status().message.empty());
    }
}

FUZZ_TEST(WeightFileFuzz, LoadWeightFileNeverCrashes)
    .WithDomains(fuzztest::Arbitrary<std::string>());

}
