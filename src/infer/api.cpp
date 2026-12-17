#include "infer/rookie_infer.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>

#include "common/status.h"
#include "infer/inference.h"

namespace {

void write_output(char* output, std::size_t output_size, const std::string& text) {
    if (output == nullptr || output_size == 0) {
        return;
    }
    const std::size_t count = std::min(text.size(), output_size - 1U);
    std::memcpy(output, text.data(), count);
    output[count] = '\0';
}

}

extern "C" unsigned int rookie_infer_abi_version(void) {
    return ROOKIE_INFER_ABI_VERSION;
}

extern "C" int rookie_infer_run(const RookieInferRequest* request, char* output,
                                std::size_t output_size) {
    std::ostringstream log;
    int code = 1;
    try {
        if (request == nullptr) {
            log << "error: request is null\n";
        } else if (request->input_path == nullptr || request->input_path[0] == '\0') {
            log << "error: input path is empty\n";
        } else if (request->model_type == nullptr || request->model_type[0] == '\0') {
            log << "error: model type is empty\n";
        } else {
            const auto model_type = rookie::infer::parse_model_type(request->model_type);
            if (!model_type) {
                log << "error: 不支持的模型类型: " << request->model_type << '\n';
            } else {
                rookie::infer::Options options;
                options.input = request->input_path;
                options.model_type = *model_type;
                if (request->model_path != nullptr) {
                    options.model = request->model_path;
                }
                if (request->output_prefix != nullptr) {
                    options.output_prefix = request->output_prefix;
                }
                options.width = request->width;
                options.height = request->height;
                options.threshold = request->threshold;
                const rookie::common::Status status =
                    rookie::infer::run_inference(options, log);
                if (status.ok()) {
                    code = 0;
                } else {
                    log << "error: " << status.message << '\n';
                }
            }
        }
    } catch (const std::exception& error) {
        log << "error: " << error.what() << '\n';
    } catch (...) {
        log << "error: unknown exception\n";
    }
    write_output(output, output_size, log.str());
    return code;
}
