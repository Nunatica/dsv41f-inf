#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DSV4F_TAIL_HD __host__ __device__
#else
#define DSV4F_TAIL_HD
#endif

// IDs retain their original top-k positions, including absent format slots.
// A zero-weight dummy local ID must not protect a real expert of the same ID.
// The caller applies this only to cache misses in small main-model passes.
DSV4F_TAIL_HD inline bool ggml_dsv4f_tail_only(
    int32_t expert, int position, int rank, int nk, int nt,
    const int32_t * ids, size_t id_token_stride,
    const float * weights, size_t weight_stride, size_t weight_token_stride) {
    if (rank <= 0 || position < rank || rank >= nk) return false;
    for (int t = 0; t < nt; ++t) {
        const auto * row = reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + t*id_token_stride);
        const auto * w = reinterpret_cast<const char *>(weights) + t*weight_token_stride;
        for (int k = 0; k < rank; ++k) {
            if (row[k] == expert && *reinterpret_cast<const float *>(w + k*weight_stride) != 0) return false;
        }
    }
    return true;
}

#undef DSV4F_TAIL_HD
