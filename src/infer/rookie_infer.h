#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ROOKIE_INFER_ABI_VERSION 1U

typedef struct RookieInferRequest {
    const char* input_path;
    const char* model_type;
    const char* model_path;
    const char* output_prefix;
    int width;
    int height;
    float threshold;
} RookieInferRequest;

unsigned int rookie_infer_abi_version(void);

int rookie_infer_run(const RookieInferRequest* request, char* output,
                     size_t output_size);

#ifdef __cplusplus
}
#endif
