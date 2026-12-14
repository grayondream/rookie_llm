#include "ops/cpu_features.h"

#include <cstdlib>

namespace rookie::ops {

bool cpu_avx2_fma_available() {
#if defined(ROOKIE_WITH_CPU_SIMD) && \
    (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
    static const bool available = []() {
        if (const char* value = std::getenv("ROOKIE_DISABLE_AVX2");
            value != nullptr && value[0] != '\0' && value[0] != '0') {
            return false;
        }
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return available;
#else
    return false;
#endif
}

}
