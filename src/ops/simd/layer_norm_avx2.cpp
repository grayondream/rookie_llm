#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <cmath>
#include <cstddef>
#include <immintrin.h>

namespace rookie::ops::simd {
namespace {

inline __m256 join_floats(__m128 low, __m128 high) {
    const __m256 low_vector = _mm256_castps128_ps256(low);
    return _mm256_insertf128_ps(low_vector, high, 1);
}

inline __m256d clamp_non_negative(__m256d value) {
    const __m256d negative = _mm256_cmp_pd(value, _mm256_setzero_pd(), _CMP_LT_OQ);
    return _mm256_blendv_pd(value, _mm256_setzero_pd(), negative);
}

}

void layer_norm_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                     const tensor::Tensor& bias, const LayerNormParams& params,
                     tensor::Tensor& out) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t height = static_cast<std::size_t>(input.dim(2));
    const std::size_t width = static_cast<std::size_t>(input.dim(3));
    const std::size_t pixel_count = height * width;
    const double inverse_channels = 1.0 / static_cast<double>(channels);
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.data_ptr();
    float* out_data = out.data_ptr();
    const __m256d inverse_channels_vector = _mm256_set1_pd(inverse_channels);
    const __m256 eps_vector = _mm256_set1_ps(params.eps);
    const __m256 one_vector = _mm256_set1_ps(1.0F);
    const __m256d zero_double = _mm256_setzero_pd();

    for (std::size_t n = 0; n < batch; ++n) {
        const std::size_t batch_offset = n * channels * pixel_count;
        std::size_t pixel = 0;
        for (; pixel + 8 <= pixel_count; pixel += 8) {
            __m256d sum_low = zero_double;
            __m256d sum_high = zero_double;
            __m256d squares_low = zero_double;
            __m256d squares_high = zero_double;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const __m256 values = _mm256_loadu_ps(
                    input_data + batch_offset + channel * pixel_count + pixel);
                const __m256d low = _mm256_cvtps_pd(_mm256_castps256_ps128(values));
                const __m256d high =
                    _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1));
                sum_low = _mm256_add_pd(sum_low, low);
                sum_high = _mm256_add_pd(sum_high, high);
                squares_low = _mm256_add_pd(squares_low, _mm256_mul_pd(low, low));
                squares_high = _mm256_add_pd(squares_high, _mm256_mul_pd(high, high));
            }
            const __m256d mean_low = _mm256_mul_pd(sum_low, inverse_channels_vector);
            const __m256d mean_high = _mm256_mul_pd(sum_high, inverse_channels_vector);
            __m256d variance_low = _mm256_sub_pd(
                _mm256_mul_pd(squares_low, inverse_channels_vector),
                _mm256_mul_pd(mean_low, mean_low));
            __m256d variance_high = _mm256_sub_pd(
                _mm256_mul_pd(squares_high, inverse_channels_vector),
                _mm256_mul_pd(mean_high, mean_high));
            variance_low = clamp_non_negative(variance_low);
            variance_high = clamp_non_negative(variance_high);
            const __m256 variance_vector =
                join_floats(_mm256_cvtpd_ps(variance_low), _mm256_cvtpd_ps(variance_high));
            const __m256 inverse_std = _mm256_div_ps(
                one_vector,
                _mm256_sqrt_ps(_mm256_add_ps(variance_vector, eps_vector)));
            const __m256 mean_vector =
                join_floats(_mm256_cvtpd_ps(mean_low), _mm256_cvtpd_ps(mean_high));
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const std::size_t index =
                    batch_offset + channel * pixel_count + pixel;
                const __m256 value = _mm256_loadu_ps(input_data + index);
                const __m256 centered = _mm256_sub_ps(value, mean_vector);
                const __m256 scaled = _mm256_mul_ps(centered, inverse_std);
                const __m256 weighted =
                    _mm256_mul_ps(scaled, _mm256_set1_ps(weight_data[channel]));
                _mm256_storeu_ps(
                    out_data + index,
                    _mm256_add_ps(weighted, _mm256_set1_ps(bias_data[channel])));
            }
        }
        for (; pixel < pixel_count; ++pixel) {
            double sum = 0.0;
            double sum_squares = 0.0;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const double value = static_cast<double>(
                    input_data[batch_offset + channel * pixel_count + pixel]);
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
                const std::size_t index =
                    batch_offset + channel * pixel_count + pixel;
                out_data[index] = (input_data[index] - static_cast<float>(mean)) *
                                      inverse_std * weight_data[channel] +
                                  bias_data[channel];
            }
        }
    }
}

}

#endif
