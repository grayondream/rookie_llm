#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <cmath>
#include <cstddef>
#include <vector>
#include <immintrin.h>

namespace rookie::ops::simd {

void batch_norm_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                     const tensor::Tensor& bias, const tensor::Tensor& running_mean,
                     const tensor::Tensor& running_var, const BatchNormParams& params,
                     tensor::Tensor& out) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t plane = static_cast<std::size_t>(input.dim(2) * input.dim(3));
    std::vector<float> scale(channels);
    std::vector<float> shift(channels);
    for (std::size_t channel = 0; channel < channels; ++channel) {
        scale[channel] = weight[channel] / std::sqrt(running_var[channel] + params.eps);
        shift[channel] = bias[channel] - running_mean[channel] * scale[channel];
    }
    const float* input_data = input.data_ptr();
    float* out_data = out.data_ptr();
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const std::size_t base = (n * channels + channel) * plane;
            const __m256 scale_vector = _mm256_set1_ps(scale[channel]);
            const __m256 shift_vector = _mm256_set1_ps(shift[channel]);
            std::size_t index = 0;
            for (; index + 8 <= plane; index += 8) {
                const __m256 value = _mm256_loadu_ps(input_data + base + index);
                _mm256_storeu_ps(
                    out_data + base + index,
                    _mm256_add_ps(_mm256_mul_ps(value, scale_vector), shift_vector));
            }
            for (; index < plane; ++index) {
                out_data[base + index] = input_data[base + index] * scale[channel] +
                                         shift[channel];
            }
        }
    }
}

}

#endif
