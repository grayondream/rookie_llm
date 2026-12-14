#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <cstddef>
#include <immintrin.h>

namespace rookie::ops::simd {

void add_avx2(const tensor::Tensor& lhs, const tensor::Tensor& rhs, tensor::Tensor& out) {
    const std::size_t count = lhs.numel();
    const float* left = lhs.data_ptr();
    const float* right = rhs.data_ptr();
    float* result = out.data_ptr();
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const __m256 a = _mm256_loadu_ps(left + index);
        const __m256 b = _mm256_loadu_ps(right + index);
        _mm256_storeu_ps(result + index, _mm256_add_ps(a, b));
    }
    for (; index < count; ++index) {
        result[index] = left[index] + right[index];
    }
}

void add_inplace_avx2(tensor::Tensor& lhs, const tensor::Tensor& rhs) {
    const std::size_t count = lhs.numel();
    float* left = lhs.data_ptr();
    const float* right = rhs.data_ptr();
    std::size_t index = 0;
    for (; index + 8 <= count; index += 8) {
        const __m256 a = _mm256_loadu_ps(left + index);
        const __m256 b = _mm256_loadu_ps(right + index);
        _mm256_storeu_ps(left + index, _mm256_add_ps(a, b));
    }
    for (; index < count; ++index) {
        left[index] += right[index];
    }
}

}

#endif
