#pragma once
#include <cuda_runtime_api.h>
#include <cstdio>

namespace basalt::core {
// Diagnostic build only. A nonzero peek is a thread-local observation, not proof this stage caused it.
// Stay on the calling thread's current card. Never clear a pending status or switch devices to sample one.
inline void start_trace_5497(const char* stage, bool fence = false) {
    const auto pending = cudaPeekAtLastError();
    if (!fence) {
        std::fprintf(stderr, "[5497] %s peek=%d\n", stage, static_cast<int>(pending));
        return;
    }
    int dev = -1;
    const auto query = cudaGetDevice(&dev);
    const auto sync = cudaDeviceSynchronize();
    std::fprintf(stderr, "[5497] %s peek=%d device_query=%d device=%d sync=%d\n", stage,
                 static_cast<int>(pending), static_cast<int>(query), query == cudaSuccess ? dev : -1,
                 static_cast<int>(sync));
}
}  // namespace basalt::core
