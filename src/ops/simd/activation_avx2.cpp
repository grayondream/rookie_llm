#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <cstddef>
#include <immintrin.h>

namespace rookie::ops::simd {

void relu_avx2(const tensor::Tensor& input, tensor::Tensor& out) {
    const std::size_t count = input.numel();
    const float* source = input.data_ptr();
    float* destination = out.data_ptr();
    const __m256 zero = _mm256_setzero_ps();
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const __m256 value = _mm256_loadu_ps(source + index);
        _mm256_storeu_ps(destination + index, _mm256_max_ps(value, zero));
    }
    for (; index < count; ++index) {
        const float value = source[index];
        destination[index] = value > 0.0F ? value : 0.0F;
    }
}

}

#endif
