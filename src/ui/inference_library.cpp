#include "ui/inference_library.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <system_error>

#include "infer/rookie_infer.h"

namespace rookie::ui {

namespace {

class LibraryHandle {
public:
    explicit LibraryHandle(void* handle) : handle_(handle) {}
    ~LibraryHandle() {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }
    LibraryHandle(const LibraryHandle&) = delete;
    LibraryHandle& operator=(const LibraryHandle&) = delete;

    [[nodiscard]] void* get() const noexcept {
        return handle_;
    }

private:
    void* handle_{nullptr};
};

template <typename Function>
bool load_symbol(void* handle, const char* name, Function& function, std::string& error) {
    dlerror();
    void* symbol = dlsym(handle, name);
    const char* message = dlerror();
    if (message != nullptr) {
        error = message;
        return false;
    }
    static_assert(sizeof(Function) == sizeof(symbol));
    std::memcpy(&function, &symbol, sizeof(Function));
    return true;
}

}

common::Result<InferenceRunOutput> run_inference_library(
    const std::filesystem::path& library_path, const InferenceRequest& request) {
    std::error_code error;
    if (!std::filesystem::exists(library_path, error)) {
        return common::Status::error(common::StatusCode::NotFound,
                                     "inference library not found: " +
                                         library_path.string());
    }
    void* raw_handle = dlopen(library_path.string().c_str(), RTLD_NOW | RTLD_LOCAL);
    if (raw_handle == nullptr) {
        const char* message = dlerror();
        return common::Status::error(common::StatusCode::Internal,
                                     "failed to load inference library: " +
                                         std::string(message != nullptr ? message : "unknown"));
    }
    LibraryHandle handle(raw_handle);

    using AbiVersionFunction = unsigned int (*)();
    using RunFunction = int (*)(const RookieInferRequest*, char*, std::size_t);
    AbiVersionFunction abi_version = nullptr;
    RunFunction run_function = nullptr;
    std::string symbol_error;
    if (!load_symbol(handle.get(), "rookie_infer_abi_version", abi_version,
                     symbol_error) ||
        !load_symbol(handle.get(), "rookie_infer_run", run_function, symbol_error)) {
        return common::Status::error(common::StatusCode::Internal,
                                     "invalid inference library: " + symbol_error);
    }
    const unsigned int version = abi_version();
    if (version != ROOKIE_INFER_ABI_VERSION) {
        return common::Status::error(
            common::StatusCode::Unsupported,
            "unsupported inference library ABI version: " + std::to_string(version));
    }

    RookieInferRequest native{};
    native.input_path = request.input_path.c_str();
    native.model_type = request.model_type.c_str();
    native.model_path = request.model_path.c_str();
    const std::string cache_prefix = request.cache_prefix.string();
    native.output_prefix = cache_prefix.c_str();
    native.width = request.width;
    native.height = request.height;
    native.threshold = request.threshold;

    std::array<char, 64 * 1024> output{};
    const int result =
        run_function(&native, output.data(), output.size());
    InferenceRunOutput run_output;
    run_output.success = result == 0;
    run_output.output = output.data();
    if (!run_output.success && run_output.output.empty()) {
        run_output.output = "inference failed with code " + std::to_string(result) + "\n";
    }
    return run_output;
}

std::filesystem::path resolve_inference_library_path() {
    if (const char* value = std::getenv("ROOKIE_INFER_LIB");
        value != nullptr && value[0] != '\0') {
        return std::filesystem::path{value};
    }
    std::error_code error;
    const std::filesystem::path self =
        std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) {
        const std::filesystem::path sibling =
            self.parent_path() / "librookie_infer.so";
        if (std::filesystem::exists(sibling, error)) {
            return sibling;
        }
    }
    return std::filesystem::path{"librookie_infer.so"};
}

std::string last_non_empty_line(const std::string& text) {
    const std::size_t end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) {
        return {};
    }
    const std::size_t begin = text.rfind('\n', end);
    if (begin == std::string::npos) {
        return text.substr(0, end + 1U);
    }
    return text.substr(begin + 1U, end - begin);
}

}
