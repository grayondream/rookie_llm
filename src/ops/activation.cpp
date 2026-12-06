#include "ops/activation.h"

#include <cstddef>
#include <string>

namespace rookie::ops {

common::Result<tensor::Tensor> relu(const tensor::Tensor& input) {
    if (input.dtype() != tensor::kDefaultDType) {
        return common::Status::error(common::StatusCode::Unsupported,
                                     "relu: input dtype " +
                                         std::string(tensor::to_string(input.dtype())) +
                                         " is not supported");
    }

    tensor::Tensor out{input.shape()};
    for (std::size_t index = 0; index < input.numel(); ++index) {
        const float value = input[index];
        out[index] = value > 0.0F ? value : 0.0F;
    }
    return out;
}

}
