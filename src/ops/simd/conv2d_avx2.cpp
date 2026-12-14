#if defined(__AVX2__) && defined(__FMA__)

#include "ops/simd/avx2_ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <immintrin.h>

namespace rookie::ops::simd {
namespace {

enum WindowKind : int {
    kWindowZero = 0,
    kWindowFull = 1,
    kWindowMasked = 2,
    kWindowShifted = 3,
};

struct WindowLoad {
    int kind{kWindowZero};
    std::ptrdiff_t offset{0};
    __m256i mask{};
    __m256i permute{};
    __m256i out_mask{};
};

struct Chunk {
    std::size_t offset{0};
    int lanes{0};
    bool all_full{false};
    __m256i store_mask{};
    std::size_t window_base{0};
};

__m256i mask_from_bits(unsigned int bits) {
    return _mm256_setr_epi32(
        (bits & 1U) != 0U ? -1 : 0, (bits & 2U) != 0U ? -1 : 0,
        (bits & 4U) != 0U ? -1 : 0, (bits & 8U) != 0U ? -1 : 0,
        (bits & 16U) != 0U ? -1 : 0, (bits & 32U) != 0U ? -1 : 0,
        (bits & 64U) != 0U ? -1 : 0, (bits & 128U) != 0U ? -1 : 0);
}

WindowLoad make_window(std::int64_t start, int lanes, std::size_t in_w) {
    WindowLoad result{};
    result.kind = kWindowZero;
    result.offset = 0;
    result.mask = _mm256_setzero_si256();
    result.permute = _mm256_setzero_si256();
    result.out_mask = _mm256_setzero_si256();
    if (lanes <= 0) {
        return result;
    }
    if (start >= 0) {
        unsigned int valid_bits = 0;
        for (int lane = 0; lane < lanes; ++lane) {
            const std::int64_t index = start + static_cast<std::int64_t>(lane);
            if (index >= 0 && static_cast<std::size_t>(index) < in_w) {
                valid_bits |= 1U << static_cast<unsigned int>(lane);
            }
        }
        if (valid_bits == 0U) {
            return result;
        }
        result.offset = static_cast<std::ptrdiff_t>(start);
        if (valid_bits == 0xFFU) {
            result.kind = kWindowFull;
            return result;
        }
        result.kind = kWindowMasked;
        result.mask = mask_from_bits(valid_bits);
        return result;
    }
    const int shift = static_cast<int>(-start);
    if (shift >= 8) {
        return result;
    }
    int count = lanes - shift;
    if (static_cast<std::size_t>(count) > in_w) {
        count = static_cast<int>(in_w);
    }
    if (count > 8 - shift) {
        count = 8 - shift;
    }
    if (count <= 0) {
        return result;
    }
    const unsigned int source_bits = (1U << static_cast<unsigned int>(count)) - 1U;
    result.kind = kWindowShifted;
    result.mask = mask_from_bits(source_bits);
    result.out_mask =
        mask_from_bits(source_bits << static_cast<unsigned int>(shift));
    std::int32_t indices[8]{};
    for (int lane = 0; lane < 8; ++lane) {
        if (lane >= shift && lane < shift + count) {
            indices[lane] = lane - shift;
        } else {
            indices[lane] = 0;
        }
    }
    result.permute =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(indices));
    return result;
}

__attribute__((always_inline)) inline __m256 load_window(const float* row,
                                                         const WindowLoad& window) {
    if (window.kind == kWindowFull) {
        return _mm256_loadu_ps(row + window.offset);
    }
    if (window.kind == kWindowMasked) {
        return _mm256_maskload_ps(row + window.offset, window.mask);
    }
    if (window.kind == kWindowShifted) {
        __m256 values = _mm256_maskload_ps(row, window.mask);
        values = _mm256_permutevar8x32_ps(values, window.permute);
        return _mm256_and_ps(values, _mm256_castsi256_ps(window.out_mask));
    }
    return _mm256_setzero_ps();
}

__attribute__((always_inline)) inline void store_chunk(float* destination, __m256 value,
                                                       const Chunk& chunk) {
    if (chunk.lanes == 8) {
        _mm256_storeu_ps(destination, value);
    } else {
        _mm256_maskstore_ps(destination, chunk.store_mask, value);
    }
}

std::vector<Chunk> build_chunks(std::size_t out_w, std::size_t in_w,
                                std::int64_t pad_w, std::size_t kernel_w,
                                std::vector<WindowLoad>& windows) {
    const std::size_t chunk_count = (out_w + 7U) / 8U;
    std::vector<Chunk> chunks;
    chunks.reserve(chunk_count);
    windows.clear();
    windows.reserve(chunk_count * kernel_w);
    for (std::size_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
        Chunk chunk;
        chunk.offset = chunk_index * 8U;
        const std::size_t remaining = out_w - chunk.offset;
        chunk.lanes = static_cast<int>(std::min<std::size_t>(8U, remaining));
        chunk.all_full = true;
        chunk.store_mask =
            chunk.lanes == 8
                ? _mm256_set1_epi32(-1)
                : mask_from_bits((1U << static_cast<unsigned int>(chunk.lanes)) - 1U);
        chunk.window_base = windows.size();
        for (std::size_t kw = 0; kw < kernel_w; ++kw) {
            const std::int64_t start =
                static_cast<std::int64_t>(chunk.offset) - pad_w +
                static_cast<std::int64_t>(kw);
            const WindowLoad window = make_window(start, chunk.lanes, in_w);
            if (window.kind != kWindowFull) {
                chunk.all_full = false;
            }
            windows.push_back(window);
        }
        chunks.push_back(chunk);
    }
    return chunks;
}

void conv2d_pointwise_group1(const tensor::Tensor& input, const tensor::Tensor& weight,
                             const tensor::Tensor& bias, tensor::Tensor& out) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t out_channels = static_cast<std::size_t>(weight.dim(0));
    const std::size_t spatial = static_cast<std::size_t>(out.dim(2) * out.dim(3));
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc_start = 0; oc_start < out_channels; oc_start += 8U) {
            const std::size_t remaining = out_channels - oc_start;
            if (remaining >= 8U) {
                const float* w0 = weight_data + (oc_start + 0U) * in_channels;
                const float* w1 = weight_data + (oc_start + 1U) * in_channels;
                const float* w2 = weight_data + (oc_start + 2U) * in_channels;
                const float* w3 = weight_data + (oc_start + 3U) * in_channels;
                const float* w4 = weight_data + (oc_start + 4U) * in_channels;
                const float* w5 = weight_data + (oc_start + 5U) * in_channels;
                const float* w6 = weight_data + (oc_start + 6U) * in_channels;
                const float* w7 = weight_data + (oc_start + 7U) * in_channels;
                const float b0 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 0U];
                const float b1 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 1U];
                const float b2 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 2U];
                const float b3 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 3U];
                const float b4 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 4U];
                const float b5 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 5U];
                const float b6 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 6U];
                const float b7 = bias_data == nullptr ? 0.0F : bias_data[oc_start + 7U];
                std::size_t spatial_index = 0;
                for (; spatial_index + 8U <= spatial; spatial_index += 8U) {
                    __m256 a0 = _mm256_set1_ps(b0);
                    __m256 a1 = _mm256_set1_ps(b1);
                    __m256 a2 = _mm256_set1_ps(b2);
                    __m256 a3 = _mm256_set1_ps(b3);
                    __m256 a4 = _mm256_set1_ps(b4);
                    __m256 a5 = _mm256_set1_ps(b5);
                    __m256 a6 = _mm256_set1_ps(b6);
                    __m256 a7 = _mm256_set1_ps(b7);
                    for (std::size_t ic = 0; ic < in_channels; ++ic) {
                        const __m256 x = _mm256_loadu_ps(
                            input_data + (n * in_channels + ic) * spatial + spatial_index);
                        a0 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w0 + ic), a0);
                        a1 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w1 + ic), a1);
                        a2 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w2 + ic), a2);
                        a3 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w3 + ic), a3);
                        a4 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w4 + ic), a4);
                        a5 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w5 + ic), a5);
                        a6 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w6 + ic), a6);
                        a7 = _mm256_fmadd_ps(x, _mm256_broadcast_ss(w7 + ic), a7);
                    }
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 0U) * spatial +
                            spatial_index,
                        a0);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 1U) * spatial +
                            spatial_index,
                        a1);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 2U) * spatial +
                            spatial_index,
                        a2);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 3U) * spatial +
                            spatial_index,
                        a3);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 4U) * spatial +
                            spatial_index,
                        a4);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 5U) * spatial +
                            spatial_index,
                        a5);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 6U) * spatial +
                            spatial_index,
                        a6);
                    _mm256_storeu_ps(
                        out_data + (n * out_channels + oc_start + 7U) * spatial +
                            spatial_index,
                        a7);
                }
                for (; spatial_index < spatial; ++spatial_index) {
                    const float* weights[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
                    const float biases[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
                    for (std::size_t offset = 0; offset < 8U; ++offset) {
                        float sum = biases[offset];
                        for (std::size_t ic = 0; ic < in_channels; ++ic) {
                            sum += input_data[(n * in_channels + ic) * spatial +
                                              spatial_index] *
                                   weights[offset][ic];
                        }
                        out_data[(n * out_channels + oc_start + offset) * spatial +
                                 spatial_index] = sum;
                    }
                }
            } else {
                for (std::size_t oc = oc_start; oc < out_channels; ++oc) {
                    const float* w = weight_data + oc * in_channels;
                    const float b = bias_data == nullptr ? 0.0F : bias_data[oc];
                    std::size_t spatial_index = 0;
                    for (; spatial_index + 8U <= spatial; spatial_index += 8U) {
                        __m256 accumulator = _mm256_set1_ps(b);
                        for (std::size_t ic = 0; ic < in_channels; ++ic) {
                            const __m256 x = _mm256_loadu_ps(
                                input_data + (n * in_channels + ic) * spatial +
                                spatial_index);
                            accumulator =
                                _mm256_fmadd_ps(x, _mm256_broadcast_ss(w + ic), accumulator);
                        }
                        _mm256_storeu_ps(
                            out_data + (n * out_channels + oc) * spatial +
                                spatial_index,
                            accumulator);
                    }
                    for (; spatial_index < spatial; ++spatial_index) {
                        float sum = b;
                        for (std::size_t ic = 0; ic < in_channels; ++ic) {
                            sum += input_data[(n * in_channels + ic) * spatial +
                                              spatial_index] *
                                   w[ic];
                        }
                        out_data[(n * out_channels + oc) * spatial + spatial_index] =
                            sum;
                    }
                }
            }
        }
    }
}

void conv2d_pointwise_grouped(const tensor::Tensor& input, const tensor::Tensor& weight,
                              const tensor::Tensor& bias, tensor::Tensor& out,
                              const Conv2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t out_channels = static_cast<std::size_t>(weight.dim(0));
    const std::size_t groups = static_cast<std::size_t>(params.groups);
    const std::size_t in_per_group = in_channels / groups;
    const std::size_t out_per_group = out_channels / groups;
    const std::size_t spatial = static_cast<std::size_t>(out.dim(2) * out.dim(3));
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < out_channels; ++oc) {
            const std::size_t group = oc / out_per_group;
            const std::size_t input_base = group * in_per_group;
            const float* w = weight_data + oc * in_per_group;
            const float b = bias_data == nullptr ? 0.0F : bias_data[oc];
            std::size_t spatial_index = 0;
            for (; spatial_index + 8U <= spatial; spatial_index += 8U) {
                __m256 accumulator = _mm256_set1_ps(b);
                for (std::size_t local_ic = 0; local_ic < in_per_group; ++local_ic) {
                    const __m256 x = _mm256_loadu_ps(
                        input_data +
                        (n * in_channels + input_base + local_ic) * spatial +
                        spatial_index);
                    accumulator = _mm256_fmadd_ps(
                        x, _mm256_broadcast_ss(w + local_ic), accumulator);
                }
                _mm256_storeu_ps(
                    out_data + (n * out_channels + oc) * spatial + spatial_index,
                    accumulator);
            }
            for (; spatial_index < spatial; ++spatial_index) {
                float sum = b;
                for (std::size_t local_ic = 0; local_ic < in_per_group; ++local_ic) {
                    sum += input_data[(n * in_channels + input_base + local_ic) *
                                          spatial +
                                      spatial_index] *
                           w[local_ic];
                }
                out_data[(n * out_channels + oc) * spatial + spatial_index] = sum;
            }
        }
    }
}

void conv2d_stride1_group1(const tensor::Tensor& input, const tensor::Tensor& weight,
                           const tensor::Tensor& bias, tensor::Tensor& out,
                           const Conv2dParams& params) {
    const std::size_t batch = static_cast<std::size_t>(input.dim(0));
    const std::size_t in_channels = static_cast<std::size_t>(input.dim(1));
    const std::size_t in_h = static_cast<std::size_t>(input.dim(2));
    const std::size_t in_w = static_cast<std::size_t>(input.dim(3));
    const std::size_t out_channels = static_cast<std::size_t>(weight.dim(0));
    const std::size_t kernel_h = static_cast<std::size_t>(weight.dim(2));
    const std::size_t kernel_w = static_cast<std::size_t>(weight.dim(3));
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const std::size_t kernel_size = kernel_h * kernel_w;
    const std::size_t weight_row = in_channels * kernel_size;
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();
    std::vector<WindowLoad> windows;
    const std::vector<Chunk> chunks =
        build_chunks(out_w, in_w, params.pad_w, kernel_w, windows);

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t chunk_index = 0; chunk_index < chunks.size();
             ++chunk_index) {
            const Chunk& chunk = chunks[chunk_index];
            const WindowLoad* chunk_windows =
                windows.data() + chunk.window_base;
            for (std::size_t oc_start = 0; oc_start < out_channels; oc_start += 8U) {
                const std::size_t remaining = out_channels - oc_start;
                if (remaining >= 8U) {
                    const float* w0 = weight_data + (oc_start + 0U) * weight_row;
                    const float* w1 = weight_data + (oc_start + 1U) * weight_row;
                    const float* w2 = weight_data + (oc_start + 2U) * weight_row;
                    const float* w3 = weight_data + (oc_start + 3U) * weight_row;
                    const float* w4 = weight_data + (oc_start + 4U) * weight_row;
                    const float* w5 = weight_data + (oc_start + 5U) * weight_row;
                    const float* w6 = weight_data + (oc_start + 6U) * weight_row;
                    const float* w7 = weight_data + (oc_start + 7U) * weight_row;
                    const float b0 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 0U];
                    const float b1 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 1U];
                    const float b2 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 2U];
                    const float b3 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 3U];
                    const float b4 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 4U];
                    const float b5 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 5U];
                    const float b6 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 6U];
                    const float b7 =
                        bias_data == nullptr ? 0.0F : bias_data[oc_start + 7U];
                    for (std::size_t oh = 0; oh < out_h; ++oh) {
                        const std::int64_t start_h =
                            static_cast<std::int64_t>(oh) * params.stride_h -
                            params.pad_h;
                        __m256 a0 = _mm256_set1_ps(b0);
                        __m256 a1 = _mm256_set1_ps(b1);
                        __m256 a2 = _mm256_set1_ps(b2);
                        __m256 a3 = _mm256_set1_ps(b3);
                        __m256 a4 = _mm256_set1_ps(b4);
                        __m256 a5 = _mm256_set1_ps(b5);
                        __m256 a6 = _mm256_set1_ps(b6);
                        __m256 a7 = _mm256_set1_ps(b7);
                        for (std::size_t ic = 0; ic < in_channels; ++ic) {
                            const float* input_plane =
                                input_data +
                                (n * in_channels + ic) * in_h * in_w;
                            const std::size_t channel_weight = ic * kernel_size;
                            for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                                const std::int64_t ih = start_h +
                                                        static_cast<std::int64_t>(kh);
                                if (ih < 0 ||
                                    static_cast<std::size_t>(ih) >= in_h) {
                                    continue;
                                }
                                const float* row =
                                    input_plane + static_cast<std::size_t>(ih) * in_w;
                                const std::size_t kernel_offset =
                                    channel_weight + kh * kernel_w;
                                const float* k0 = w0 + kernel_offset;
                                const float* k1 = w1 + kernel_offset;
                                const float* k2 = w2 + kernel_offset;
                                const float* k3 = w3 + kernel_offset;
                                const float* k4 = w4 + kernel_offset;
                                const float* k5 = w5 + kernel_offset;
                                const float* k6 = w6 + kernel_offset;
                                const float* k7 = w7 + kernel_offset;
                                if (chunk.all_full) {
                                    for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                        const __m256 x = _mm256_loadu_ps(
                                            row + chunk_windows[kw].offset);
                                        a0 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k0 + kw), a0);
                                        a1 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k1 + kw), a1);
                                        a2 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k2 + kw), a2);
                                        a3 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k3 + kw), a3);
                                        a4 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k4 + kw), a4);
                                        a5 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k5 + kw), a5);
                                        a6 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k6 + kw), a6);
                                        a7 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k7 + kw), a7);
                                    }
                                } else {
                                    for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                        const __m256 x =
                                            load_window(row, chunk_windows[kw]);
                                        a0 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k0 + kw), a0);
                                        a1 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k1 + kw), a1);
                                        a2 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k2 + kw), a2);
                                        a3 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k3 + kw), a3);
                                        a4 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k4 + kw), a4);
                                        a5 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k5 + kw), a5);
                                        a6 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k6 + kw), a6);
                                        a7 = _mm256_fmadd_ps(
                                            x, _mm256_broadcast_ss(k7 + kw), a7);
                                    }
                                }
                            }
                        }
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 0U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a0, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 1U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a1, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 2U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a2, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 3U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a3, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 4U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a4, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 5U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a5, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 6U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a6, chunk);
                        store_chunk(
                            out_data +
                                ((n * out_channels + oc_start + 7U) * out_h + oh) *
                                    out_w +
                                chunk.offset,
                            a7, chunk);
                    }
                } else {
                    for (std::size_t oc = oc_start; oc < out_channels; ++oc) {
                        const float* w = weight_data + oc * weight_row;
                        const float b =
                            bias_data == nullptr ? 0.0F : bias_data[oc];
                        for (std::size_t oh = 0; oh < out_h; ++oh) {
                            const std::int64_t start_h =
                                static_cast<std::int64_t>(oh) * params.stride_h -
                                params.pad_h;
                            __m256 accumulator = _mm256_set1_ps(b);
                            for (std::size_t ic = 0; ic < in_channels; ++ic) {
                                const float* input_plane =
                                    input_data +
                                    (n * in_channels + ic) * in_h * in_w;
                                const std::size_t channel_weight = ic * kernel_size;
                                for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                                    const std::int64_t ih =
                                        start_h + static_cast<std::int64_t>(kh);
                                    if (ih < 0 ||
                                        static_cast<std::size_t>(ih) >= in_h) {
                                        continue;
                                    }
                                    const float* row =
                                        input_plane +
                                        static_cast<std::size_t>(ih) * in_w;
                                    const float* kernel =
                                        w + channel_weight + kh * kernel_w;
                                    if (chunk.all_full) {
                                        for (std::size_t kw = 0; kw < kernel_w;
                                             ++kw) {
                                            const __m256 x = _mm256_loadu_ps(
                                                row + chunk_windows[kw].offset);
                                            accumulator = _mm256_fmadd_ps(
                                                x, _mm256_broadcast_ss(kernel + kw),
                                                accumulator);
                                        }
                                    } else {
                                        for (std::size_t kw = 0; kw < kernel_w;
                                             ++kw) {
                                            const __m256 x = load_window(
                                                row, chunk_windows[kw]);
                                            accumulator = _mm256_fmadd_ps(
                                                x, _mm256_broadcast_ss(kernel + kw),
                                                accumulator);
                                        }
                                    }
                                }
                            }
                            store_chunk(
                                out_data +
                                    ((n * out_channels + oc) * out_h + oh) * out_w +
                                    chunk.offset,
                                accumulator, chunk);
                        }
                    }
                }
            }
        }
    }
}

void conv2d_stride1_grouped(const tensor::Tensor& input, const tensor::Tensor& weight,
                            const tensor::Tensor& bias, tensor::Tensor& out,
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
    const std::size_t out_h = static_cast<std::size_t>(out.dim(2));
    const std::size_t out_w = static_cast<std::size_t>(out.dim(3));
    const std::size_t kernel_size = kernel_h * kernel_w;
    const float* input_data = input.data_ptr();
    const float* weight_data = weight.data_ptr();
    const float* bias_data = bias.empty() ? nullptr : bias.data_ptr();
    float* out_data = out.data_ptr();
    std::vector<WindowLoad> windows;
    const std::vector<Chunk> chunks =
        build_chunks(out_w, in_w, params.pad_w, kernel_w, windows);

    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < out_channels; ++oc) {
            const std::size_t group = oc / out_per_group;
            const std::size_t input_base = group * in_per_group;
            const float* weight_channel =
                weight_data + oc * in_per_group * kernel_size;
            const float b = bias_data == nullptr ? 0.0F : bias_data[oc];
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                const std::int64_t start_h =
                    static_cast<std::int64_t>(oh) * params.stride_h - params.pad_h;
                for (std::size_t chunk_index = 0; chunk_index < chunks.size();
                     ++chunk_index) {
                    const Chunk& chunk = chunks[chunk_index];
                    const WindowLoad* chunk_windows =
                        windows.data() + chunk.window_base;
                    __m256 accumulator = _mm256_set1_ps(b);
                    for (std::size_t local_ic = 0; local_ic < in_per_group;
                         ++local_ic) {
                        const std::size_t ic = input_base + local_ic;
                        const float* input_plane =
                            input_data + (n * in_channels + ic) * in_h * in_w;
                        const float* kernel =
                            weight_channel + local_ic * kernel_size;
                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const std::int64_t ih =
                                start_h + static_cast<std::int64_t>(kh);
                            if (ih < 0 || static_cast<std::size_t>(ih) >= in_h) {
                                continue;
                            }
                            const float* row =
                                input_plane + static_cast<std::size_t>(ih) * in_w;
                            const float* kernel_row = kernel + kh * kernel_w;
                            if (chunk.all_full) {
                                for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                    const __m256 x = _mm256_loadu_ps(
                                        row + chunk_windows[kw].offset);
                                    accumulator = _mm256_fmadd_ps(
                                        x, _mm256_broadcast_ss(kernel_row + kw),
                                        accumulator);
                                }
                            } else {
                                for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                    const __m256 x =
                                        load_window(row, chunk_windows[kw]);
                                    accumulator = _mm256_fmadd_ps(
                                        x, _mm256_broadcast_ss(kernel_row + kw),
                                        accumulator);
                                }
                            }
                        }
                    }
                    store_chunk(
                        out_data +
                            ((n * out_channels + oc) * out_h + oh) * out_w +
                            chunk.offset,
                        accumulator, chunk);
                }
            }
        }
    }
}

}

void conv2d_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                 const tensor::Tensor& bias, tensor::Tensor& out,
                 const Conv2dParams& params) {
    const std::size_t kernel_h = static_cast<std::size_t>(weight.dim(2));
    const std::size_t kernel_w = static_cast<std::size_t>(weight.dim(3));
    const bool pointwise = kernel_h == 1U && kernel_w == 1U && params.stride_h == 1 &&
                           params.stride_w == 1 && params.pad_h == 0 && params.pad_w == 0;
    if (pointwise) {
        if (params.groups == 1) {
            conv2d_pointwise_group1(input, weight, bias, out);
        } else {
            conv2d_pointwise_grouped(input, weight, bias, out, params);
        }
        return;
    }
    if (params.groups == 1) {
        conv2d_stride1_group1(input, weight, bias, out, params);
    } else {
        conv2d_stride1_grouped(input, weight, bias, out, params);
    }
}

}

#endif
