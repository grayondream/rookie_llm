#include "ops/activation.h"

#include <cmath>
#include <cstddef>
#include <string>

#include "ops/cpu_features.h"
#if defined(ROOKIE_WITH_CPU_SIMD)
#include "ops/simd/avx2_ops.h"
#endif

namespace rookie::ops {

common::Result<tensor::Tensor> relu(const tensor::Tensor& input) {
    if (input.dtype() != tensor::kDefaultDType) {
        return common::Status::error(common::StatusCode::Unsupported,
                                     "relu: input dtype " +
                                         std::string(tensor::to_string(input.dtype())) +
                                         " is not supported");
    }

    tensor::Tensor out{input.shape()};
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::relu_avx2(input, out);
        return out;
    }
#endif
    for (std::size_t index = 0; index < input.numel(); ++index) {
        const float value = input[index];
        out[index] = value > 0.0F ? value : 0.0F;
    }
    return out;
}

common::Result<tensor::Tensor> gelu(const tensor::Tensor& input) {
    if (input.dtype() != tensor::kDefaultDType) {
        return common::Status::error(common::StatusCode::Unsupported,
                                     "gelu: input dtype " +
                                         std::string(tensor::to_string(input.dtype())) +
                                         " is not supported");
    }

    constexpr float kInvSqrtTwo = 0.70710678118654752440F;
    tensor::Tensor out{input.shape()};
    for (std::size_t index = 0; index < input.numel(); ++index) {
        const float value = input[index];
        out[index] = 0.5F * value * (1.0F + std::erf(value * kInvSqrtTwo));
    }
    return out;
}

}
