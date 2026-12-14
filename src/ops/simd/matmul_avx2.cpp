#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <cstddef>
#include <immintrin.h>

namespace rookie::ops::simd {

void matmul_avx2(const tensor::Tensor& lhs, const tensor::Tensor& rhs,
                 tensor::Tensor& out) {
    const std::size_t rows = static_cast<std::size_t>(lhs.dim(0));
    const std::size_t inner = static_cast<std::size_t>(lhs.dim(1));
    const std::size_t columns = static_cast<std::size_t>(rhs.dim(1));
    const float* left = lhs.data_ptr();
    const float* right = rhs.data_ptr();
    float* result = out.data_ptr();

    std::size_t row = 0;
    for (; row + 4 <= rows; row += 4) {
        std::size_t column = 0;
        for (; column + 16 <= columns; column += 16) {
            __m256 c00 = _mm256_setzero_ps();
            __m256 c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps();
            __m256 c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps();
            __m256 c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps();
            __m256 c31 = _mm256_setzero_ps();
            for (std::size_t index = 0; index < inner; ++index) {
                const __m256 b0 = _mm256_loadu_ps(right + index * columns + column);
                const __m256 b1 =
                    _mm256_loadu_ps(right + index * columns + column + 8);
                const __m256 a0 = _mm256_broadcast_ss(left + (row + 0) * inner + index);
                const __m256 a1 = _mm256_broadcast_ss(left + (row + 1) * inner + index);
                const __m256 a2 = _mm256_broadcast_ss(left + (row + 2) * inner + index);
                const __m256 a3 = _mm256_broadcast_ss(left + (row + 3) * inner + index);
                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
            }
            _mm256_storeu_ps(result + (row + 0) * columns + column, c00);
            _mm256_storeu_ps(result + (row + 0) * columns + column + 8, c01);
            _mm256_storeu_ps(result + (row + 1) * columns + column, c10);
            _mm256_storeu_ps(result + (row + 1) * columns + column + 8, c11);
            _mm256_storeu_ps(result + (row + 2) * columns + column, c20);
            _mm256_storeu_ps(result + (row + 2) * columns + column + 8, c21);
            _mm256_storeu_ps(result + (row + 3) * columns + column, c30);
            _mm256_storeu_ps(result + (row + 3) * columns + column + 8, c31);
        }
        for (; column + 8 <= columns; column += 8) {
            __m256 c0 = _mm256_setzero_ps();
            __m256 c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps();
            __m256 c3 = _mm256_setzero_ps();
            for (std::size_t index = 0; index < inner; ++index) {
                const __m256 b = _mm256_loadu_ps(right + index * columns + column);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(left + (row + 0) * inner + index),
                                     b, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(left + (row + 1) * inner + index),
                                     b, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(left + (row + 2) * inner + index),
                                     b, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(left + (row + 3) * inner + index),
                                     b, c3);
            }
            _mm256_storeu_ps(result + (row + 0) * columns + column, c0);
            _mm256_storeu_ps(result + (row + 1) * columns + column, c1);
            _mm256_storeu_ps(result + (row + 2) * columns + column, c2);
            _mm256_storeu_ps(result + (row + 3) * columns + column, c3);
        }
        for (; column < columns; ++column) {
            for (std::size_t offset = 0; offset < 4; ++offset) {
                float sum = 0.0F;
                for (std::size_t index = 0; index < inner; ++index) {
                    sum = _mm_cvtss_f32(_mm_fmadd_ss(
                        _mm_set_ss(left[(row + offset) * inner + index]),
                        _mm_set_ss(right[index * columns + column]),
                        _mm_set_ss(sum)));
                }
                result[(row + offset) * columns + column] = sum;
            }
        }
    }
    for (; row < rows; ++row) {
        std::size_t column = 0;
        for (; column + 8 <= columns; column += 8) {
            __m256 c = _mm256_setzero_ps();
            for (std::size_t index = 0; index < inner; ++index) {
                const __m256 b = _mm256_loadu_ps(right + index * columns + column);
                const __m256 a = _mm256_broadcast_ss(left + row * inner + index);
                c = _mm256_fmadd_ps(a, b, c);
            }
            _mm256_storeu_ps(result + row * columns + column, c);
        }
        for (; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t index = 0; index < inner; ++index) {
                sum += left[row * inner + index] * right[index * columns + column];
            }
            result[row * columns + column] = sum;
        }
    }
}

}

#endif
