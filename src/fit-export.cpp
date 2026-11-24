#include "fit-export.h"
#include "resident-fit.h"
#include "routing-table.h"
#include "direct-weights.h"
#include "llama-model-loader.h"
#include "models/deepseek41.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <system_error>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
constexpr size_t chunk = 8ull << 20;
void require(bool value, const std::string & why) { if (!value) throw std::runtime_error(why); }
void io_error(const char * what) { throw std::system_error(errno, std::generic_category(), what); }

// Bound dirty output/page-cache memory while streaming large GGUFs. Publish
// atomically only after all bytes have been synced, without replacing a file.
class output_file {
    int fd = -1;
    fs::path temporary, destination;
    uint64_t position = 0, dropped = 0;
public:
    explicit output_file(const fs::path & path) : destination(path) {
        std::string pattern = (path.parent_path() / ("." + path.filename().string() + ".partial-XXXXXX")).string();
        std::vector<char> name(pattern.begin(), pattern.end()); name.push_back(0);
        fd = mkstemp(name.data());
        if (fd < 0) io_error("create export temporary file");
        temporary = name.data();
    }
    ~output_file() { if (fd >= 0) close(fd); if (!temporary.empty()) unlink(temporary.c_str()); }
    void trim_cache() {
        if (fdatasync(fd)) io_error("sync exported weights");
        const uint64_t page = sysconf(_SC_PAGESIZE), end = position / page * page;
        if (end > dropped) {
            const int error = posix_fadvise(fd, dropped, end - dropped, POSIX_FADV_DONTNEED);
            if (error) throw std::system_error(error, std::generic_category(), "release exported file cache");
            dropped = end;
        }
    }
    void write(const void * data, uint64_t size) {
        auto * bytes = static_cast<const uint8_t *>(data);
        while (size) {
            const size_t n = std::min<uint64_t>(size, chunk - (position - dropped));
            ssize_t done = ::write(fd, bytes, n);
            if (done < 0) { if (errno == EINTR) continue; io_error("write exported weights"); }
            require(done > 0, "short export write");
            bytes += done; size -= done; position += done;
            if (position - dropped >= chunk) trim_cache();
        }
    }
    void pad(uint64_t target) {
        require(target >= position, "GGUF export offsets overlap");
        static const uint8_t zero[4096]{};
        while (position < target) write(zero, std::min<uint64_t>(sizeof(zero), target - position));
    }
    void publish(uint64_t expected) {
        require(position == expected, "exported file size mismatch");
        trim_cache();
        if (fsync(fd)) io_error("sync exported model");
        if (close(fd)) { fd = -1; io_error("close exported model"); } fd = -1;
#ifdef SYS_renameat2
        if (syscall(SYS_renameat2, AT_FDCWD, temporary.c_str(), AT_FDCWD, destination.c_str(), 1) == 0) {
            temporary.clear(); return;
        }
        if (errno != ENOSYS && errno != EINVAL) io_error("publish exported model without overwrite");
#endif
        if (link(temporary.c_str(), destination.c_str())) io_error("publish exported model without overwrite");
        unlink(temporary.c_str()); temporary.clear();
    }
};
}

void dsv4f_export_fit(const std::string & input, const std::string & output, bool dry_run) {
    const auto source_path = fs::absolute(input), destination = fs::absolute(output);
    require(destination.extension() == ".gguf", "output path must end in .gguf");
    require(!fs::exists(destination) && !fs::is_symlink(destination), "output already exists; refusing to overwrite: " + destination.string());
    require(dsv4f_resident_fit_enabled(), "export requires DSV4F_RAM_FIT=1");
    ggml_backend_load_all();
    dsv4f_routing_init(source_path.string());
    auto params = llama_model_default_params();
    params.no_alloc = true; params.no_host = true; params.use_extra_bufts = false;
    params.n_gpu_layers = 0; params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    const llama_model_tensor_buft_override overrides[] = {{"\\.ffn_(gate|up|down)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    params.tensor_buft_overrides = overrides;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(source_path.c_str(), params), llama_model_free);
    auto * native = dynamic_cast<llama_model_deepseek41 *>(model.get());
    require(native, "cannot plan native Q4 export");

    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, source_path.string(), splits, nullptr,
        LLAMA_LOAD_MODE_DIRECT_IO, true, true, false, nullptr, nullptr);
    for (const auto & file : loader.files) require(file->has_direct_io(), "export input shards require O_DIRECT");
    ggml_context_ptr tensors(ggml_init({(native->weights.size() + 1) * ggml_tensor_overhead(), nullptr, true}));
    require(bool(tensors), "cannot allocate export tensor descriptors");
    std::map<std::string, ggml_tensor *> selected;
    uint64_t other = 0;
    std::set<std::string> expert_names;
    std::vector<dsv4f_fit_group> groups;
    for (size_t layer = 0; layer < native->tiers.size(); ++layer) {
        require(native->tiers[layer].size() == 1, "export requires one expert format per layer");
        const auto & tier = native->tiers[layer][0];
        groups.push_back({int(layer), {}});
        std::vector<int32_t> keep(tier.gate->ne[2], -1);
        for (size_t id = 0; id < tier.local.size(); ++id) if (tier.local[id] >= 0) keep.at(tier.local[id]) = id;
        require(std::find(keep.begin(), keep.end(), -1) == keep.end(), "incomplete packed expert IDs");
        int projection = 0;
        for (auto * original : {tier.gate, tier.up, tier.down}) {
            const auto & source = loader.require_weight(original->name);
            auto * tensor = ggml_dup_tensor(tensors.get(), source.tensor); ggml_set_name(tensor, original->name);
            loader.compact_experts(tensor, keep);
            selected.emplace(tensor->name, tensor); expert_names.insert(tensor->name);
            groups.back().tensors[projection++] = tensor;
        }
    }
    for (const auto & entry : native->weights) if (entry.second && !expert_names.count(entry.first)) {
        const auto & source = loader.require_weight(entry.first.c_str());
        auto * tensor = ggml_dup_tensor(tensors.get(), source.tensor); ggml_set_name(tensor, entry.first.c_str());
        selected.emplace(entry.first, tensor); other += ggml_nbytes(tensor);
    }
    loader.resident_fit = std::make_unique<dsv4f_resident_fit>(groups, other);
    for (size_t layer = 0; layer < groups.size(); ++layer)
        require(groups[layer].tensors[0]->type == native->tiers[layer][0].gate->type, "export plan differs from runtime RAM fit");

    gguf_context_ptr meta(gguf_init_empty()); gguf_set_kv(meta.get(), loader.metadata);
    std::vector<std::string> remove;
    for (int64_t i = 0; i < gguf_get_n_kv(meta.get()); ++i) {
        const std::string key = gguf_get_key(meta.get(), i);
        if (key.rfind("split.", 0) == 0) remove.push_back(key);
    }
    for (const auto & key : remove) gguf_remove_key(meta.get(), key.c_str());
    gguf_set_val_u32(meta.get(), "dsv4f.export.version", 1);
    gguf_set_val_bool(meta.get(), "dsv4f.export.engram_external", true);
    gguf_set_val_str(meta.get(), "dsv4f.export.source", source_path.filename().c_str());
    gguf_set_val_u32(meta.get(), "dsv4f.export.pruning_percent", std::stoul(std::getenv("DSV4F_ADAPTIVE_PRUNING")));
    gguf_set_val_u64(meta.get(), "dsv4f.export.ram_budget_bytes", dsv4f_ram_budget());
    gguf_set_val_u32(meta.get(), "general.quantization_version", GGML_QNT_VERSION);
    const bool has_q3 = std::any_of(groups.begin(), groups.end(), [](const auto & g) { return g.tensors[0]->type == GGML_TYPE_Q3_K; });
    const bool has_q2 = std::any_of(groups.begin(), groups.end(), [](const auto & g) { return g.tensors[0]->type == GGML_TYPE_Q2_0; });
    if (has_q3 || has_q2) gguf_set_val_u32(meta.get(), "general.file_type", has_q3 ? LLAMA_FTYPE_MOSTLY_Q3_K_M : LLAMA_FTYPE_MOSTLY_Q2_0);
    uint64_t expert_bytes = 0, parameters = 0, largest = 0;
    for (size_t layer = 0; layer < groups.size(); ++layer) {
        auto * gate = groups[layer].tensors[0]; const auto & keep = loader.expert_slices.at(gate->name);
        const std::string key = "dsv4f.export.layer." + std::to_string(layer) + ".expert_ids";
        gguf_set_arr_data(meta.get(), key.c_str(), GGUF_TYPE_INT32, keep.data(), keep.size());
        for (auto * t : groups[layer].tensors) { expert_bytes += ggml_nbytes(t); parameters += ggml_nelements(t); largest = std::max<uint64_t>(largest, ggml_nbytes(t)); }
    }
    for (const auto & entry : selected) gguf_add_tensor(meta.get(), entry.second);
    const uint64_t header = gguf_get_meta_size(meta.get());
    uint64_t length = header;
    for (int64_t id = 0; id < gguf_get_n_tensors(meta.get()); ++id) {
        const auto bytes = gguf_get_tensor_size(meta.get(), id);
        const uint64_t end = header + gguf_get_tensor_offset(meta.get(), id) + bytes;
        length = std::max(length, (end + gguf_get_alignment(meta.get()) - 1) / gguf_get_alignment(meta.get()) * gguf_get_alignment(meta.get()));
    }
    nlohmann::json report = {{"output", destination.string()}, {"file_bytes", length},
        {"resident_expert_bytes", expert_bytes}, {"expert_bpw", double(expert_bytes) * 8 / parameters},
        {"largest_expert_tensor_bytes", largest}, {"engram_external", true}, {"dry_run", dry_run}};
    std::printf("%s\n", report.dump(2).c_str()); std::fflush(stdout);
    model.reset();
    if (dry_run) return;

    fs::create_directories(destination.parent_path());
    require(fs::space(destination.parent_path()).available >= length, "insufficient free disk space for exported model");
    output_file file(destination);
    std::vector<uint8_t> buffer(std::max<uint64_t>(chunk, header));
    gguf_get_meta_data(meta.get(), buffer.data()); file.write(buffer.data(), header);
    for (int64_t id = 0; id < gguf_get_n_tensors(meta.get()); ++id) {
        const std::string name = gguf_get_tensor_name(meta.get(), id);
        auto * tensor = selected.at(name); const auto & source = loader.require_weight(name.c_str());
        file.pad(header + gguf_get_tensor_offset(meta.get(), id));
        std::fprintf(stderr, "[dsv4f-export] %lld/%lld %s (%zu bytes)\n", (long long)id + 1,
            (long long)gguf_get_n_tensors(meta.get()), name.c_str(), ggml_nbytes(tensor));
        if (expert_names.count(name)) {
            ggml_tensor * batch[] = {tensor};
            ggml_backend_buffer_ptr storage(ggml_backend_buft_alloc_buffer_n(ggml_backend_cpu_buffer_type(), batch, 1));
            require(bool(storage), "cannot allocate export expert tensor");
            loader.resident_fit->load(tensor, source.tensor, loader.files.at(source.idx)->file_id(), source.offs, loader.expert_slices.at(name), true);
            file.write(tensor->data, ggml_nbytes(tensor)); tensor->data = nullptr; tensor->buffer = nullptr;
        } else for (uint64_t offset = 0; offset < ggml_nbytes(tensor); offset += chunk) {
            const size_t n = std::min<uint64_t>(chunk, ggml_nbytes(tensor) - offset);
            dsv4f_direct_read(loader.files.at(source.idx)->file_id(), buffer.data(), n, source.offs + offset);
            file.write(buffer.data(), n);
        }
    }
    file.pad(length); file.publish(length);
    std::fprintf(stderr, "[dsv4f-export] saved %s (%llu bytes)\n", destination.c_str(), (unsigned long long)length);
}
