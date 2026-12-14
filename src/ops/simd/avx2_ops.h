#pragma once

#include "ops/batch_norm.h"
#include "ops/conv2d.h"
#include "ops/layer_norm.h"
#include "tensor/tensor.h"

namespace rookie::ops::simd {

void conv2d_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                 const tensor::Tensor& bias, tensor::Tensor& out,
                 const Conv2dParams& params);

void layer_norm_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                     const tensor::Tensor& bias, const LayerNormParams& params,
                     tensor::Tensor& out);

void matmul_avx2(const tensor::Tensor& lhs, const tensor::Tensor& rhs,
                 tensor::Tensor& out);

void relu_avx2(const tensor::Tensor& input, tensor::Tensor& out);

void batch_norm_avx2(const tensor::Tensor& input, const tensor::Tensor& weight,
                     const tensor::Tensor& bias, const tensor::Tensor& running_mean,
                     const tensor::Tensor& running_var, const BatchNormParams& params,
                     tensor::Tensor& out);

void add_avx2(const tensor::Tensor& lhs, const tensor::Tensor& rhs, tensor::Tensor& out);

void add_inplace_avx2(tensor::Tensor& lhs, const tensor::Tensor& rhs);

}
