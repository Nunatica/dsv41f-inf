#pragma once
#include "ggml-cpp.h"
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_file;
bool dsv4f_resident_fit_enabled();
struct dsv4f_fit_group {
    int layer;
    std::array<ggml_tensor *, 3> tensors;
};

// Metadata and small per-tensor importance vectors only; never maps model weights.
class dsv4f_resident_fit {
public:
    dsv4f_resident_fit(const std::vector<dsv4f_fit_group> & groups, uint64_t other_bytes);
    ~dsv4f_resident_fit();
    void load(ggml_tensor * tensor, const ggml_tensor * source, int fd, uint64_t offset,
              const std::vector<int32_t> & keep, bool check);
private:
    gguf_context_ptr metadata;
    ggml_context_ptr context;
    std::unique_ptr<llama_file> file;
};
