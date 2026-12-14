#include "ops/matmul.h"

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
using tensor::Shape;
using tensor::Tensor;

Status validate_operands(const Tensor& lhs, const Tensor& rhs) {
    if (lhs.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "matmul: lhs dtype " + std::string(tensor::to_string(lhs.dtype())) +
                                 " is not supported");
    }
    if (rhs.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "matmul: rhs dtype " + std::string(tensor::to_string(rhs.dtype())) +
                                 " is not supported");
    }
    if (lhs.rank() != 2) {
        return Status::error(StatusCode::ShapeMismatch,
                             "matmul: lhs rank must be 2, got " + lhs.shape().to_string());
    }
    if (rhs.rank() != 2) {
        return Status::error(StatusCode::ShapeMismatch,
                             "matmul: rhs rank must be 2, got " + rhs.shape().to_string());
    }
    if (lhs.dim(1) != rhs.dim(0)) {
        return Status::error(StatusCode::ShapeMismatch,
                             "matmul: inner dimensions mismatch, lhs " +
                                 lhs.shape().to_string() + " and rhs " + rhs.shape().to_string());
    }
    return Status::success();
}

void multiply_into(const Tensor& lhs, const Tensor& rhs, Tensor& out) {
#if defined(ROOKIE_WITH_CPU_SIMD)
    if (cpu_avx2_fma_available()) {
        simd::matmul_avx2(lhs, rhs, out);
        return;
    }
#endif
    const std::size_t rows = static_cast<std::size_t>(lhs.dim(0));
    const std::size_t inner = static_cast<std::size_t>(lhs.dim(1));
    const std::size_t columns = static_cast<std::size_t>(rhs.dim(1));
    const float* left = lhs.data_ptr();
    const float* right = rhs.data_ptr();
    float* result = out.data_ptr();

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t index = 0; index < inner; ++index) {
                sum += left[row * inner + index] * right[index * columns + column];
            }
            result[row * columns + column] = sum;
        }
    }
}

}

common::Result<tensor::Tensor> matmul(const tensor::Tensor& lhs, const tensor::Tensor& rhs) {
    const Status inputs = validate_operands(lhs, rhs);
    if (!inputs.ok()) {
        return inputs;
    }

    Tensor out{Shape{lhs.dim(0), rhs.dim(1)}};
    multiply_into(lhs, rhs, out);
    return out;
}

common::Status matmul(const tensor::Tensor& lhs, const tensor::Tensor& rhs,
                      tensor::Tensor& out) {
    const Status inputs = validate_operands(lhs, rhs);
    if (!inputs.ok()) {
        return inputs;
    }
    if (&out == &lhs || &out == &rhs) {
        return Status::error(StatusCode::InvalidArgument,
                             "matmul: output tensor must not alias an input");
    }

    const Shape expected{lhs.dim(0), rhs.dim(1)};
    if (out.shape() != expected) {
        return Status::error(StatusCode::ShapeMismatch,
                             "matmul: output shape must be " + expected.to_string() + ", got " +
                                 out.shape().to_string());
    }
    if (out.dtype() != tensor::kDefaultDType) {
        return Status::error(StatusCode::Unsupported,
                             "matmul: output dtype " +
                                 std::string(tensor::to_string(out.dtype())) + " is not supported");
    }

    multiply_into(lhs, rhs, out);
    return Status::success();
}

}
