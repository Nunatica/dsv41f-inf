#include "resident-fit.h"
#include "direct-weights.h"
#include "llama-mmap.h"
#include "ggml-quants.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
constexpr uint64_t MiB = 1ull << 20;
uint64_t option(const char * name, uint64_t fallback, uint64_t maximum) {
    const char * raw = std::getenv(name);
    if (!raw) return fallback;
    const std::string s = raw;
    if (s.empty() || s.size() > 10 || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error(std::string("invalid ") + name);
    const uint64_t value = std::stoull(s);
    if (value > maximum) throw std::runtime_error(std::string("out of range: ") + name);
    return value;
}
uint64_t group_bytes(const dsv4f_fit_group & group, ggml_type type) {
    uint64_t bytes = 0;
    for (auto * t : group.tensors) bytes += ggml_row_size(type, t->ne[0]) * t->ne[1] * t->ne[2];
    return bytes;
}
void set_type(ggml_tensor * t, ggml_type type) {
    t->type = type;
    t->nb[0] = ggml_type_size(type);
    t->nb[1] = ggml_row_size(type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
}

// Q2_0's stock quantizer ignores imatrix. Fit mode optimizes its existing
// {-1,0,1,2} codebook scale against weighted squared error, preserving the ABI.
void weighted_q2(const float * x, void * output, int64_t rows, int64_t columns, const float * importance) {
    auto * out = static_cast<block_q2_0 *>(output);
    for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < columns; c += QK2_0) {
        const float * values = x + r * columns + c;
        block_q2_0 best;
        quantize_row_q2_0_ref(values, &best, QK2_0);
        auto error = [&](const block_q2_0 & block) {
            const double scale = ggml_fp16_to_fp32(block.d);
            double result = 0;
            for (int j = 0; j < QK2_0; ++j) {
                const int q = int((block.qs[j / 4] >> (2 * (j % 4))) & 3) - 1;
                const double delta = values[j] - scale * q;
                result += importance[c + j] * delta * delta;
            }
            return result;
        };
        double best_error = error(best);
        const float initial = ggml_fp16_to_fp32(best.d);
        for (float sign : {1.f, -1.f}) {
            float scale = initial * sign;
            for (int iteration = 0; iteration < 5 && scale != 0; ++iteration) {
                block_q2_0 candidate{};
                candidate.d = ggml_fp32_to_fp16(scale);
                scale = ggml_fp16_to_fp32(candidate.d);
                if (!scale || !std::isfinite(scale)) break;
                double numerator = 0, denominator = 0;
                for (int j = 0; j < QK2_0; ++j) {
                    const int q = int(std::clamp(std::round(values[j] / scale), -1.f, 2.f));
                    candidate.qs[j / 4] |= uint8_t(q + 1) << (2 * (j % 4));
                    numerator += double(importance[c + j]) * values[j] * q;
                    denominator += double(importance[c + j]) * q * q;
                }
                const double e = error(candidate);
                if (e < best_error) { best_error = e; best = candidate; }
                if (!denominator) break;
                scale = numerator / denominator;
            }
        }
        *out++ = best;
    }
}
}

bool dsv4f_resident_fit_enabled() {
    const char * value = std::getenv("DSV4F_RAM_FIT");
    if (value && std::strcmp(value, "0") && std::strcmp(value, "1"))
        throw std::runtime_error("DSV4F_RAM_FIT must be 0 or 1");
    return value && !std::strcmp(value, "1");
}

dsv4f_resident_fit::dsv4f_resident_fit(const std::vector<dsv4f_fit_group> & groups, uint64_t other_bytes) {
    const uint64_t budget = dsv4f_ram_budget();
    const uint64_t reserve = option("DSV4F_FIT_RESERVE_MIB", 8192, 16777216) * MiB;
    // Includes all non-expert payloads, even GPU weights: deliberately conservative.
    if (!budget || budget <= reserve || other_bytes >= budget - reserve)
        throw std::runtime_error("RAM fit: budget cannot cover non-expert weights and runtime reserve");
    const uint64_t ceiling = budget - reserve - other_bytes;
    const char * path = std::getenv("DSV4F_IMATRIX");
    if (!path || !*path) throw std::runtime_error("RAM fit requires DSV4F_IMATRIX");
    ggml_context * ctx = nullptr;
    metadata.reset(gguf_init_from_file(path, {true, &ctx}));
    context.reset(ctx);
    if (!metadata || !context) throw std::runtime_error("RAM fit requires a GGUF imatrix");
    file = std::make_unique<llama_file>(path, "rb", true);
    if (!file->has_direct_io()) throw std::runtime_error("RAM fit imatrix requires O_DIRECT");
    uint64_t original = 0, bytes = 0;
    std::vector<ggml_type> types(groups.size(), GGML_TYPE_Q3_K);
    for (const auto & group : groups) {
        for (auto * t : group.tensors) {
            if (t->data || t->type != GGML_TYPE_MXFP4 || t->ne[3] != 1 || t->ne[0] % 256)
                throw std::runtime_error("RAM fit requires unallocated, native MXFP4 expert tensors");
            const std::string name = t->name;
            auto * sums = ggml_get_tensor(context.get(), (name + ".in_sum2").c_str());
            auto * counts = ggml_get_tensor(context.get(), (name + ".counts").c_str());
            // Compaction changed ne[2]; the original expert dimension is
            // checked against the source again when loading.
            if (!sums || !counts || sums->type != GGML_TYPE_F32 || counts->type != GGML_TYPE_F32 ||
                sums->ne[0] != t->ne[0] || ggml_nelements(sums) != t->ne[0] * ggml_nelements(counts))
                throw std::runtime_error("RAM fit imatrix name/shape mismatch: " + name);
            for (auto * item : {sums, counts}) {
                const int id = gguf_find_tensor(metadata.get(), item->name);
                const uint64_t offset = gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), id);
                if (offset > file->size() || ggml_nbytes(item) > file->size() - offset)
                    throw std::runtime_error("RAM fit imatrix data is truncated: " + name);
            }
            original += ggml_nbytes(t);
        }
        bytes += group_bytes(group, GGML_TYPE_Q3_K);
    }
    if (original <= ceiling) {
        std::fill(types.begin(), types.end(), GGML_TYPE_MXFP4);
        bytes = original;
    } else if (bytes > ceiling) {
        // Minimize the number of layers using Q2_0. Keep gate/up/down types equal.
        std::vector<size_t> order(groups.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return group_bytes(groups[a], GGML_TYPE_Q3_K) - group_bytes(groups[a], GGML_TYPE_Q2_0) >
                   group_bytes(groups[b], GGML_TYPE_Q3_K) - group_bytes(groups[b], GGML_TYPE_Q2_0);
        });
        for (size_t i : order) {
            if (bytes <= ceiling) break;
            bytes -= group_bytes(groups[i], GGML_TYPE_Q3_K) - group_bytes(groups[i], GGML_TYPE_Q2_0);
            types[i] = GGML_TYPE_Q2_0;
        }
        if (bytes > ceiling) throw std::runtime_error("RAM fit: retained experts cannot fit even in Q2_0; increase RAM budget");
    }
    nlohmann::json layers = nlohmann::json::array();
    for (size_t i = 0; i < groups.size(); ++i) {
        for (auto * t : groups[i].tensors) set_type(t, types[i]);
        layers.push_back({{"layer", groups[i].layer}, {"type", ggml_type_name(types[i])},
                          {"bytes", group_bytes(groups[i], types[i])}});
    }
    nlohmann::json report = {{"budget_bytes", budget}, {"reserve_bytes", reserve},
        {"other_weight_bytes", other_bytes}, {"source_retained_expert_bytes", original},
        {"resident_expert_bytes", bytes}, {"weight_bytes", bytes + other_bytes},
        {"imatrix", path}, {"engram_resident", false}, {"layers", layers}};
    std::fprintf(stderr, "[dsv4f-fit] retained experts %.2f -> %.2f GiB; other weights %.2f GiB; reserve %.2f GiB; cap %.2f GiB\n",
        original / double(1ull << 30), bytes / double(1ull << 30), other_bytes / double(1ull << 30),
        reserve / double(1ull << 30), budget / double(1ull << 30));
    for (const auto & layer : layers) std::fprintf(stderr, "[dsv4f-fit] layer=%d type=%s bytes=%llu\n",
        layer["layer"].get<int>(), layer["type"].get<std::string>().c_str(),
        (unsigned long long)layer["bytes"].get<uint64_t>());
    if (const char * output = std::getenv("DSV4F_FIT_REPORT")) {
        const std::string temporary = std::string(output) + ".tmp";
        { std::ofstream out(temporary); out << report.dump(2); if (!out) throw std::runtime_error("cannot write RAM fit report"); }
        if (std::rename(temporary.c_str(), output)) throw std::runtime_error("cannot publish RAM fit report");
    }
}
dsv4f_resident_fit::~dsv4f_resident_fit() = default;

void dsv4f_resident_fit::load(ggml_tensor * t, const ggml_tensor * source, int fd, uint64_t offset,
                             const std::vector<int32_t> & keep, bool check) {
    if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || !t->data)
        throw std::runtime_error("RAM fit requires CPU-resident experts (--cpu-moe --no-host)");
    if (source->type != GGML_TYPE_MXFP4 || t->ne[2] != int64_t(keep.size()))
        throw std::runtime_error("RAM fit source/retained expert shape mismatch");
    const int64_t columns = source->ne[0], rows = source->ne[1];
    auto read_importance = [&](const std::string & suffix) {
        const int id = gguf_find_tensor(metadata.get(), (std::string(t->name) + suffix).c_str());
        auto * item = ggml_get_tensor(context.get(), (std::string(t->name) + suffix).c_str());
        std::vector<float> data(ggml_nelements(item));
        file->seek(gguf_get_data_offset(metadata.get()) + gguf_get_tensor_offset(metadata.get(), id), SEEK_SET);
        file->read_raw(data.data(), data.size() * sizeof(float));
        return data;
    };
    auto importance = read_importance(".in_sum2");
    auto counts = read_importance(".counts");
    if (int64_t(counts.size()) != source->ne[2] || int64_t(importance.size()) != columns * source->ne[2])
        throw std::runtime_error("RAM fit imatrix expert count mismatch");
    for (int32_t id : keep) {
        if (id < 0 || id >= source->ne[2] || !std::isfinite(counts[id]) || counts[id] <= 0)
            throw std::runtime_error("RAM fit imatrix has no observations for retained expert");
        double sum = 0;
        for (int64_t c = 0; c < columns; ++c) {
            float & v = importance[id * columns + c];
            v /= counts[id];
            if (!std::isfinite(v) || v < 0) throw std::runtime_error("RAM fit imatrix contains invalid importance");
            sum += v;
        }
        if (!(sum > 0)) throw std::runtime_error("RAM fit imatrix has zero importance for retained expert");
    }
    std::fprintf(stderr, "[dsv4f-fit] loading %s: MXFP4 -> %s, %zu retained experts\n",
        t->name, ggml_type_name(t->type), keep.size());
    const size_t slab = std::min<int64_t>(256, rows);
    const size_t source_row = source->nb[1], dest_row = t->nb[1];
    std::atomic<size_t> next{0};
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    std::mutex mutex;
    const size_t threads = std::max<uint64_t>(1, std::min<uint64_t>(keep.size(), option("DSV4F_CPU_THREADS", 12, 256)));
    std::vector<std::thread> workers;
    auto work = [&] {
        try {
            std::vector<uint8_t> input(slab * source_row);
            std::vector<float> floats(t->type == GGML_TYPE_MXFP4 ? 0 : slab * columns);
            while (!stop) {
                const size_t packed = next.fetch_add(1);
                if (packed >= keep.size()) break;
                const int32_t id = keep[packed];
                for (int64_t row = 0; row < rows && !stop; row += slab) {
                    const int64_t n = std::min<int64_t>(slab, rows - row);
                    dsv4f_direct_read(fd, input.data(), n * source_row, offset + id * source->nb[2] + row * source_row);
                    auto * destination = static_cast<uint8_t *>(t->data) + packed * t->nb[2] + row * dest_row;
                    if (t->type == GGML_TYPE_MXFP4) std::memcpy(destination, input.data(), n * source_row);
                    else {
                        dequantize_row_mxfp4(reinterpret_cast<const block_mxfp4 *>(input.data()), floats.data(), n * columns);
                        if (t->type == GGML_TYPE_Q2_0) weighted_q2(floats.data(), destination, n, columns, importance.data() + id * columns);
                        else if (ggml_quantize_chunk(t->type, floats.data(), destination, 0, n, columns,
                                                    importance.data() + id * columns) != n * dest_row)
                            throw std::runtime_error("RAM fit quantized byte count mismatch");
                    }
                    if (check && !ggml_validate_row_data(t->type, destination, n * dest_row))
                        throw std::runtime_error("RAM fit produced invalid quantized data");
                }
            }
        } catch (...) { std::lock_guard<std::mutex> lock(mutex); if (!failure) failure = std::current_exception(); stop = true; }
    };
    try { for (size_t i = 1; i < threads; ++i) workers.emplace_back(work); }
    catch (...) { stop = true; for (auto & w : workers) w.join(); throw; }
    work();
    for (auto & worker : workers) worker.join();
    if (failure) std::rethrow_exception(failure);
}
