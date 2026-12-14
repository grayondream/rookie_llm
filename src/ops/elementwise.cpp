#include "ops/elementwise.h"

#include <cstddef>
#include <string>

#include "ops/cpu_features.h"
#if defined(ROOKIE_WITH_CPU_SIMD)
#include "ops/simd/avx2_ops.h"
#endif

namespace rookie::ops {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Tensor;

Status validate_pair(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.dtype() != tensor::kDefaultDType || rhs.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "add: only Float32 tensors are supported");
    }
    if (lhs.shape() != rhs.shape()) {
        return Status::error(StatusCode::ShapeMismatch,
                             "add: shapes must match, got " + lhs.shape().to_string() +
                                 " and " + rhs.shape().to_string());
    }
    return Status::success();
}

}

common::Result<tensor::Tensor> add(const tensor::Tensor& lhs, const tensor::Tensor& rhs) {
    const Status validation = validate_pair(lhs, rhs);
    if (!validation.ok()) {
        return validation;
    }

    Tensor out{lhs.shape()};
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::add_avx2(lhs, rhs, out);
        return out;
    }
#endif
    for (std::size_t index = 0; index < lhs.numel(); ++index) {
        out[index] = lhs[index] + rhs[index];
    }
    return out;
}

common::Status add_inplace(tensor::Tensor& lhs, const tensor::Tensor& rhs) {
    const Status validation = validate_pair(lhs, rhs);
    if (!validation.ok()) {
        return validation;
    }

#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::add_inplace_avx2(lhs, rhs);
        return Status::success();
    }
#endif
    for (std::size_t index = 0; index < lhs.numel(); ++index) {
        lhs[index] += rhs[index];
    }
    return Status::success();
}

}
