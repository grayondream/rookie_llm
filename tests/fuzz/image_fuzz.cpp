#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "fuzztest/fuzztest.h"
#include "io/image.h"

namespace {

void Rgb8ToTensorNeverCrashes(const std::string& bytes, int height, int width) {
    const auto data = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    const auto result = rookie::io::rgb8_to_tensor(data, height, width);
    if (result.ok()) {
        EXPECT_EQ(result.value().shape(),
                  (rookie::tensor::Shape{1, 3, height, width}));
        for (std::size_t index = 0; index < result.value().numel(); ++index) {
            EXPECT_TRUE(std::isfinite(result.value()[index]));
        }
    } else {
        EXPECT_FALSE(result.status().message.empty());
    }
}

FUZZ_TEST(ImageFuzz, Rgb8ToTensorNeverCrashes)
    .WithDomains(fuzztest::Arbitrary<std::string>(),
                 fuzztest::InRange(-4, 32), fuzztest::InRange(-4, 32));

}
