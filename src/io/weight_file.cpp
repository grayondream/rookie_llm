#include "io/weight_file.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rookie::io {
namespace {

using common::Status;
using common::StatusCode;
using tensor::Shape;
using tensor::Tensor;

constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kDtypeFloat32 = 0;
constexpr std::uint32_t kMaxNameLength = 4096;

Status truncated(const std::string& path, std::streamoff offset) {
    return Status::error(StatusCode::IoError,
                         path + ": truncated weight file at offset " +
                             std::to_string(offset));
}

Status read_exact(std::ifstream& input, char* data, std::size_t size,
                  const std::string& path) {
    const std::streamoff offset = input.tellg();
    input.read(data, static_cast<std::streamsize>(size));
    if (!input || static_cast<std::size_t>(input.gcount()) != size) {
        return truncated(path, offset);
    }
    return Status::success();
}

Status read_u32(std::ifstream& input, std::uint32_t& value, const std::string& path) {
    char bytes[4];
    const Status status = read_exact(input, bytes, sizeof(bytes), path);
    if (!status.ok()) {
        return status;
    }
    value = static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[0])) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[1])) << 8U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[2])) << 16U) |
            (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[3])) << 24U);
    return Status::success();
}

Status read_i64(std::ifstream& input, std::int64_t& value, const std::string& path) {
    char bytes[8];
    const Status status = read_exact(input, bytes, sizeof(bytes), path);
    if (!status.ok()) {
        return status;
    }
    std::uint64_t bits = 0;
    for (int index = 0; index < 8; ++index) {
        bits |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[index]))
                << (8U * static_cast<unsigned int>(index));
    }
    value = static_cast<std::int64_t>(bits);
    return Status::success();
}

Status ensure_remaining(std::ifstream& input, std::size_t bytes,
                        const std::string& path) {
    const std::streamoff offset = input.tellg();
    input.seekg(0, std::ios::end);
    const std::streamoff end = input.tellg();
    input.seekg(offset);
    if (end < offset) {
        return truncated(path, offset);
    }
    const auto remaining = static_cast<std::size_t>(end - offset);
    if (bytes > remaining) {
        return truncated(path, offset);
    }
    return Status::success();
}

Status read_float_data(std::ifstream& input, std::vector<float>& data,
                       const std::string& path) {
    return read_exact(input, reinterpret_cast<char*>(data.data()),
                      data.size() * sizeof(float), path);
}

Status read_tensor(std::ifstream& input, std::unordered_map<std::string, Tensor>& tensors,
                   const std::string& path) {
    std::uint32_t name_length = 0;
    Status status = read_u32(input, name_length, path);
    if (!status.ok()) {
        return status;
    }
    if (name_length == 0 || name_length > kMaxNameLength) {
        return Status::error(StatusCode::IoError,
                             path + ": invalid tensor name length " +
                                 std::to_string(name_length));
    }

    std::string name(name_length, '\0');
    status = read_exact(input, name.data(), name.size(), path);
    if (!status.ok()) {
        return status;
    }
    if (tensors.find(name) != tensors.end()) {
        return Status::error(StatusCode::IoError,
                             path + ": duplicate tensor name '" + name + "'");
    }

    std::uint32_t rank = 0;
    status = read_u32(input, rank, path);
    if (!status.ok()) {
        return status;
    }
    if (rank < 1 || rank > Shape::kMaxRank) {
        return Status::error(StatusCode::IoError,
                             path + ": tensor '" + name + "' has unsupported rank " +
                                 std::to_string(rank));
    }

    std::vector<std::int64_t> dims(rank);
    std::size_t numel = 1;
    for (std::size_t index = 0; index < dims.size(); ++index) {
        status = read_i64(input, dims[index], path);
        if (!status.ok()) {
            return status;
        }
        if (dims[index] <= 0) {
            return Status::error(StatusCode::IoError,
                                 path + ": tensor '" + name +
                                     "' has non-positive dimension");
        }
        const auto dim = static_cast<std::size_t>(dims[index]);
        if (numel > std::numeric_limits<std::size_t>::max() / dim) {
            return Status::error(StatusCode::IoError,
                                 path + ": tensor '" + name + "' element count overflows");
        }
        numel *= dim;
    }
    if (numel > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return Status::error(StatusCode::IoError,
                             path + ": tensor '" + name + "' byte count overflows");
    }
    status = ensure_remaining(input, numel * sizeof(float), path);
    if (!status.ok()) {
        return status;
    }

    std::vector<float> data(numel);
    status = read_float_data(input, data, path);
    if (!status.ok()) {
        return status;
    }

    const Shape shape{std::span<const std::int64_t>{dims}};
    tensors.emplace(std::move(name), Tensor{shape, std::move(data)});
    return Status::success();
}

}

WeightFile::WeightFile(std::unordered_map<std::string, tensor::Tensor> tensors)
    : tensors_(std::move(tensors)) {}

common::Result<WeightFile> WeightFile::load(const std::string& path) {
    if (!std::filesystem::exists(path)) {
        return Status::error(StatusCode::NotFound, path + ": weight file not found");
    }

    std::ifstream input{path, std::ios::binary};
    if (!input) {
        return Status::error(StatusCode::IoError, path + ": cannot open weight file");
    }

    char magic[4];
    Status status = read_exact(input, magic, sizeof(magic), path);
    if (!status.ok()) {
        return status;
    }
    if (std::memcmp(magic, "RKIW", sizeof(magic)) != 0) {
        return Status::error(StatusCode::IoError, path + ": invalid magic at offset 0");
    }

    std::uint32_t version = 0;
    status = read_u32(input, version, path);
    if (!status.ok()) {
        return status;
    }
    if (version != kVersion) {
        return Status::error(StatusCode::IoError,
                             path + ": unsupported version " + std::to_string(version) +
                                 " at offset 4");
    }

    std::uint32_t dtype = 0;
    status = read_u32(input, dtype, path);
    if (!status.ok()) {
        return status;
    }
    if (dtype != kDtypeFloat32) {
        return Status::error(StatusCode::IoError,
                             path + ": unsupported dtype " + std::to_string(dtype) +
                                 " at offset 8");
    }

    std::uint32_t tensor_count = 0;
    status = read_u32(input, tensor_count, path);
    if (!status.ok()) {
        return status;
    }

    std::unordered_map<std::string, Tensor> tensors;
    for (std::uint32_t index = 0; index < tensor_count; ++index) {
        status = read_tensor(input, tensors, path);
        if (!status.ok()) {
            return status;
        }
    }
    return WeightFile{std::move(tensors)};
}

const tensor::Tensor* WeightFile::find(std::string_view name) const noexcept {
    const auto iterator = tensors_.find(std::string{name});
    return iterator == tensors_.end() ? nullptr : &iterator->second;
}

std::size_t WeightFile::size() const noexcept {
    return tensors_.size();
}

}
