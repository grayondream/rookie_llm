#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "common/numeric.h"
#include "common/status.h"
#include "ops/activation.h"
#include "ops/batch_norm.h"
#include "ops/conv2d.h"
#include "ops/cpu_features.h"
#include "ops/elementwise.h"
#include "ops/layer_norm.h"
#include "ops/matmul.h"
#include "tensor/tensor.h"

namespace {

using rookie::common::nearly_equal;
using rookie::ops::BatchNormParams;
using rookie::ops::Conv2dParams;
using rookie::ops::LayerNormParams;
using rookie::ops::add;
using rookie::ops::add_inplace;
using rookie::ops::batch_norm;
using rookie::ops::conv2d;
using rookie::ops::cpu_avx2_fma_available;
using rookie::ops::layer_norm;
using rookie::ops::matmul;
using rookie::ops::relu;
using rookie::tensor::Shape;
using rookie::tensor::Tensor;

Tensor random_tensor(Shape shape, std::uint32_t seed) {
    std::mt19937 generator{seed};
    std::uniform_real_distribution<float> distribution{-1.0F, 1.0F};
    std::vector<float> values(static_cast<std::size_t>(shape.numel()));
    for (float& value : values) {
        value = distribution(generator);
    }
    return Tensor{shape, std::move(values)};
}

void expect_close(const Tensor& actual, const Tensor& expected, float atol = 1e-4F,
                  float rtol = 1e-4F) {
    ASSERT_EQ(actual.shape(), expected.shape());
    for (std::size_t index = 0; index < actual.numel(); ++index) {
        if (!nearly_equal(actual[index], expected[index], atol, rtol)) {
            EXPECT_TRUE(nearly_equal(actual[index], expected[index], atol, rtol))
                << "index=" << index << " actual=" << actual[index]
                << " expected=" << expected[index];
            return;
        }
    }
}

Tensor scalar_conv2d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const Conv2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_channels = static_cast<std::size_t>(weight.dim(0));
    const std::size_t groups = static_cast<std::size_t>(params.groups);
    const std::size_t in_per_group = in_channels / groups;
    const std::size_t out_per_group = out_channels / groups;
    const std::size_t kernel_h = static_cast<std::size_t>(weight.dim(2));
    const std::size_t kernel_w = static_cast<std::size_t>(weight.dim(3));
    const std::size_t out_h =
        static_cast<std::size_t>((input.dim(2) + 2 * params.pad_h - weight.dim(2)) /
                                     params.stride_h +
                                 1);
    const std::size_t out_w =
        static_cast<std::size_t>((input.dim(3) + 2 * params.pad_w - weight.dim(3)) /
                                     params.stride_w +
                                 1);
    Tensor out{Shape{input.dim(0), weight.dim(0), static_cast<std::int64_t>(out_h),
                     static_cast<std::int64_t>(out_w)}};
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < out_channels; ++oc) {
            const std::size_t group = oc / out_per_group;
            const std::size_t input_base = group * in_per_group;
            const double base = bias_data == nullptr ? 0.0 : bias_data[oc];
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    double sum = base;
                    for (std::size_t local_ic = 0; local_ic < in_per_group; ++local_ic) {
                        const std::size_t ic = input_base + local_ic;
                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const std::int64_t ih = static_cast<std::int64_t>(oh) *
                                                        params.stride_h -
                                                    params.pad_h +
                                                    static_cast<std::int64_t>(kh);
                            if (ih < 0 || ih >= static_cast<std::int64_t>(in_h)) {
                                continue;
                            }
                            for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                const std::int64_t iw = static_cast<std::int64_t>(ow) *
                                                            params.stride_w -
                                                        params.pad_w +
                                                        static_cast<std::int64_t>(kw);
                                if (iw < 0 || iw >= static_cast<std::int64_t>(in_w)) {
                                    continue;
                                }
                                const std::size_t input_index =
                                    ((n * in_channels + ic) * in_h +
                                     static_cast<std::size_t>(ih)) *
                                        in_w +
                                    static_cast<std::size_t>(iw);
                                const std::size_t weight_index =
                                    ((oc * in_per_group + local_ic) * kernel_h + kh) *
                                        kernel_w +
                                    kw;
                                sum += static_cast<double>(input_data[input_index]) *
                                       static_cast<double>(weight_data[weight_index]);
                            }
                        }
                    }
                    const std::size_t out_index =
                        ((n * out_channels + oc) * out_h + oh) * out_w + ow;
                    out_data[out_index] = static_cast<float>(sum);
                }
            }
        }
    }
    return out;
}

Tensor scalar_layer_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         const LayerNormParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t pixels =
        static_cast<std::size_t>(input.dim(2) * input.dim(3));
    const double inverse_channels = 1.0 / static_cast<double>(channels);
    Tensor out{input.shape()};
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.data_ptr();
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        const std::size_t batch_offset = n * channels * pixels;
        for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
            double sum = 0.0;
            double sum_squares = 0.0;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const double value = static_cast<double>(
                    input_data[batch_offset + channel * pixels + pixel]);
                sum += value;
                sum_squares += value * value;
            }
            const double mean = sum * inverse_channels;
            double variance = sum_squares * inverse_channels - mean * mean;
            if (variance < 0.0) {
                variance = 0.0;
            }
            const float inverse_std =
                1.0F / std::sqrt(static_cast<float>(variance) + params.eps);
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t index = batch_offset + channel * pixels + pixel;
                out_data[index] = (input_data[index] - static_cast<float>(mean)) *
                                      inverse_std * weight_data[channel] +
                                  bias_data[channel];
            }
        }
    }
    return out;
}

Tensor scalar_matmul(const Tensor& lhs, const Tensor& rhs) {
    const std::size_t rows = static_cast<std::size_t>(lhs.dim(0));
    const std::size_t inner = static_cast<std::size_t>(lhs.dim(1));
    const std::size_t columns = static_cast<std::size_t>(rhs.dim(1));
    Tensor out{Shape{lhs.dim(0), rhs.dim(1)}};
    const float* left = lhs.data_ptr();
    const float* right = rhs.data_ptr();
    float* result = out.data_ptr();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            double sum = 0.0;
            for (std::size_t index = 0; index < inner; ++index) {
                sum += static_cast<double>(left[row * inner + index]) *
                       static_cast<double>(right[index * columns + column]);
            }
            result[row * columns + column] = static_cast<float>(sum);
        }
    }
    return out;
}

Tensor scalar_batch_norm(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         const Tensor& mean, const Tensor& variance,
                         const BatchNormParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t plane =
        static_cast<std::size_t>(input.dim(2) * input.dim(3));
    Tensor out{input.shape()};
    const float* input_data = input.data_ptr();
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const float scale =
                weight[channel] / std::sqrt(variance[channel] + params.eps);
            const float shift = bias[channel] - mean[channel] * scale;
            const std::size_t base = (n * channels + channel) * plane;
            for (std::size_t index = 0; index < plane; ++index) {
                out_data[base + index] = input_data[base + index] * scale + shift;
            }
        }
    }
    return out;
}

Tensor scalar_relu(const Tensor& input) {
    Tensor out{input.shape()};
    for (std::size_t index = 0; index < input.numel(); ++index) {
        out[index] = input[index] > 0.0F ? input[index] : 0.0F;
    }
    return out;
}

TEST(CpuAvx2Test, MatchesCompilerProbe) {
#if defined(ROOKIE_WITH_CPU_SIMD) && \
    (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    const bool expected =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    EXPECT_EQ(cpu_avx2_fma_available(), expected);
#else
    EXPECT_FALSE(cpu_avx2_fma_available());
#endif
}

TEST(Conv2dAvx2Test, PointwiseMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{2, 17, 5, 11}, 101);
    const Tensor weight = random_tensor(Shape{13, 17, 1, 1}, 102);
    const Tensor bias = random_tensor(Shape{13}, 103);
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, PointwiseGroupedMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{2, 6, 4, 9}, 104);
    const Tensor weight = random_tensor(Shape{9, 2, 1, 1}, 105);
    const Tensor bias = random_tensor(Shape{9}, 106);
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 0, .pad_w = 0,
                              .groups = 3};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, DepthwiseLargeKernelMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{1, 4, 9, 17}, 107);
    const Tensor weight = random_tensor(Shape{4, 1, 7, 7}, 108);
    const Tensor bias = random_tensor(Shape{4}, 109);
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 3, .pad_w = 3,
                              .groups = 4};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, ThreeByThreeMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{1, 7, 6, 19}, 110);
    const Tensor weight = random_tensor(Shape{11, 7, 3, 3}, 111);
    const Tensor bias = random_tensor(Shape{11}, 112);
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, ThreeByThreeEmptyBiasMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{2, 9, 5, 15}, 113);
    const Tensor weight = random_tensor(Shape{10, 9, 3, 3}, 114);
    const Tensor bias{Shape{0}};
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, GroupedThreeByThreeMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{1, 4, 6, 13}, 115);
    const Tensor weight = random_tensor(Shape{6, 2, 3, 3}, 116);
    const Tensor bias = random_tensor(Shape{6}, 117);
    const Conv2dParams params{.stride_h = 1, .stride_w = 1, .pad_h = 1, .pad_w = 1,
                              .groups = 2};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(Conv2dAvx2Test, StridedFallbackMatchesScalarReference) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{1, 3, 7, 9}, 118);
    const Tensor weight = random_tensor(Shape{4, 3, 2, 2}, 119);
    const Tensor bias = random_tensor(Shape{4}, 120);
    const Conv2dParams params{.stride_h = 2, .stride_w = 2, .pad_h = 1, .pad_w = 1};
    const Tensor expected = scalar_conv2d(input, weight, bias, params);
    const auto actual = conv2d(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(LayerNormAvx2Test, MatchesScalarReferenceWithTailPixels) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{2, 7, 3, 5}, 121);
    const Tensor weight = random_tensor(Shape{7}, 122);
    const Tensor bias = random_tensor(Shape{7}, 123);
    const LayerNormParams params{.eps = 1e-5F};
    const Tensor expected = scalar_layer_norm(input, weight, bias, params);
    const auto actual = layer_norm(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(LayerNormAvx2Test, MatchesScalarReferenceAcrossVectors) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{1, 16, 2, 9}, 124);
    const Tensor weight = random_tensor(Shape{16}, 125);
    const Tensor bias = random_tensor(Shape{16}, 126);
    const LayerNormParams params{.eps = 1e-6F};
    const Tensor expected = scalar_layer_norm(input, weight, bias, params);
    const auto actual = layer_norm(input, weight, bias, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected, 1e-5F, 1e-4F);
}

TEST(MatmulAvx2Test, MatchesScalarReferenceWithTails) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor lhs = random_tensor(Shape{7, 13}, 127);
    const Tensor rhs = random_tensor(Shape{13, 19}, 128);
    const Tensor expected = scalar_matmul(lhs, rhs);
    const auto actual = matmul(lhs, rhs);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(ActivationAvx2Test, ReluMatchesScalarReferenceWithTail) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{37}, 129);
    const Tensor expected = scalar_relu(input);
    const auto actual = relu(input);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(BatchNormAvx2Test, MatchesScalarReferenceWithTailPlane) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor input = random_tensor(Shape{2, 3, 2, 5}, 130);
    Tensor weight{Shape{3}};
    Tensor bias{Shape{3}};
    Tensor mean{Shape{3}};
    Tensor variance{Shape{3}};
    const std::vector<float> weight_values{0.8F, -0.5F, 1.2F};
    const std::vector<float> bias_values{0.1F, 0.2F, -0.3F};
    const std::vector<float> mean_values{0.4F, -0.6F, 0.25F};
    const std::vector<float> variance_values{1.5F, 0.7F, 2.1F};
    for (std::size_t index = 0; index < 3; ++index) {
        weight[index] = weight_values[index];
        bias[index] = bias_values[index];
        mean[index] = mean_values[index];
        variance[index] = variance_values[index];
    }
    const BatchNormParams params{.eps = 1e-4F};
    const Tensor expected = scalar_batch_norm(input, weight, bias, mean, variance, params);
    const auto actual = batch_norm(input, weight, bias, mean, variance, params);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
}

TEST(ElementwiseAvx2Test, AddMatchesScalarReferenceWithTail) {
    if (!cpu_avx2_fma_available()) {
        GTEST_SKIP() << "AVX2+FMA path is unavailable";
    }
    const Tensor lhs = random_tensor(Shape{1, 3, 2, 7}, 131);
    const Tensor rhs = random_tensor(Shape{1, 3, 2, 7}, 132);
    Tensor expected{Shape{1, 3, 2, 7}};
    for (std::size_t index = 0; index < lhs.numel(); ++index) {
        expected[index] = lhs[index] + rhs[index];
    }
    const auto actual = add(lhs, rhs);
    ASSERT_TRUE(actual.ok());
    expect_close(actual.value(), expected);
    Tensor inplace = lhs;
    ASSERT_TRUE(add_inplace(inplace, rhs).ok());
    expect_close(inplace, expected);
}

}
