#include "resident-fit.h"
#include "fit-export.h"
#include "direct-weights.h"
#include "llama-model-loader.h"
#include "models/deepseek41.h"
#include "routing-table.h"
#include "ggml-quants.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

static void require(bool value, const char * why) { if (!value) throw std::runtime_error(why); }
static void env(const char * name, uint64_t value) { setenv(name, std::to_string(value).c_str(), 1); }
constexpr uint64_t MiB = 1ull << 20;

static void conversion(const std::filesystem::path & directory) {
    ggml_context_ptr src(ggml_init({64 * MiB, nullptr, false}));
    ggml_context_ptr stats(ggml_init({MiB, nullptr, false}));
    gguf_context_ptr weights(gguf_init_empty()), importance(gguf_init_empty());
    gguf_set_val_str(weights.get(), "general.architecture", "llama");
    for (int layer = 0; layer < 2; ++layer) for (const char * role : {"gate", "up", "down"}) {
        const std::string name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
        auto * tensor = ggml_new_tensor_3d(src.get(), GGML_TYPE_MXFP4, 256, 256, 32);
        ggml_set_name(tensor, name.c_str());
        std::vector<float> data(ggml_nelements(tensor));
        for (size_t i = 0; i < data.size(); ++i) data[i] = .1f * std::sin(i * .71f) + .04f * std::cos(i * .17f);
        ggml_quantize_chunk(tensor->type, data.data(), tensor->data, 0, 256 * 32, 256, nullptr);
        gguf_add_tensor(weights.get(), tensor);
        auto * sums = ggml_new_tensor_2d(stats.get(), GGML_TYPE_F32, 256, 32);
        auto * counts = ggml_new_tensor_2d(stats.get(), GGML_TYPE_F32, 1, 32);
        ggml_set_name(sums, (name + ".in_sum2").c_str());
        ggml_set_name(counts, (name + ".counts").c_str());
        for (int id = 0; id < 32; ++id) {
            static_cast<float *>(counts->data)[id] = id + 1;
            for (int c = 0; c < 256; ++c) static_cast<float *>(sums->data)[id * 256 + c] = (id + 1) * (.01f + ((id + c) % 19));
        }
        gguf_add_tensor(importance.get(), sums); gguf_add_tensor(importance.get(), counts);
    }
    const auto model = (directory / "weights.gguf").string(), imatrix = (directory / "imatrix.gguf").string();
    gguf_write_to_file(weights.get(), model.c_str(), false);
    gguf_write_to_file(importance.get(), imatrix.c_str(), false);
    setenv("DSV4F_IMATRIX", imatrix.c_str(), 1);
    for (int mode = 0; mode < 4; ++mode) for (bool pipeline : {false, true}) {
        env("DSV4F_RAM_BUDGET_MIB", mode == 0 ? 16 : mode == 3 ? 2 : 4);
        env("DSV4F_FIT_RESERVE_MIB", 1);
        std::vector<std::string> splits;
        llama_model_loader loader(nullptr, nullptr, nullptr, model, splits, nullptr,
            LLAMA_LOAD_MODE_DIRECT_IO, true, false, false, nullptr, nullptr);
        ggml_context_ptr ctx(ggml_init({MiB, nullptr, true}));
        std::vector<dsv4f_fit_group> groups;
        std::vector<int32_t> keep;
        for (int id = 1; id < 32; id += 2) keep.push_back(id);
        for (int layer = 0; layer < 2; ++layer) {
            groups.push_back({layer, {}}); int projection = 0;
            for (const char * role : {"gate", "up", "down"}) {
                const auto name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
                auto * source = loader.require_weight(name.c_str()).tensor;
                auto * t = ggml_dup_tensor(ctx.get(), source); ggml_set_name(t, name.c_str());
                loader.compact_experts(t, keep);
                groups.back().tensors[projection++] = t;
            }
        }
        try { loader.resident_fit = std::make_unique<dsv4f_resident_fit>(groups, mode == 2 ? 768 * 1024 : 0); }
        catch (const std::runtime_error &) { if (mode == 3) continue; throw; }
        require(mode != 3, "too-small budget must fail");
        require(groups[0].tensors[0]->type == (mode == 0 ? GGML_TYPE_MXFP4 : mode == 1 ? GGML_TYPE_Q3_K : GGML_TYPE_Q2_0), "budget selection");
        require(groups[1].tensors[0]->type == (mode == 0 ? GGML_TYPE_MXFP4 : GGML_TYPE_Q3_K), "mixed layer selection");
        loader.init_mappings();
        std::vector<ggml_backend_buffer_ptr> buffers;
        if (pipeline) require(loader.load_host_data_pipelined(ctx.get(), ggml_backend_cpu_buffer_type(), buffers, MiB, nullptr, nullptr), "pipeline load");
        else {
            buffers.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
            llama_buf_map map{{0, buffers.back().get()}};
            require(loader.load_all_data(ctx.get(), map, nullptr, nullptr, nullptr), "ordinary load");
        }
        bool improved = false;
        for (const auto & group : groups) for (auto * tensor : group.tensors) {
            auto * original = ggml_get_tensor(src.get(), tensor->name);
            std::vector<float> decoded(256 * 256), actual(decoded.size()), importance_row(256);
            std::vector<uint8_t> reference(tensor->nb[2]);
            for (size_t packed = 0; packed < keep.size(); ++packed) {
                const int id = keep[packed];
                const auto * raw = static_cast<const uint8_t *>(original->data) + id * original->nb[2];
                const auto * got = static_cast<const uint8_t *>(tensor->data) + packed * tensor->nb[2];
                if (tensor->type == GGML_TYPE_MXFP4) { require(!std::memcmp(raw, got, tensor->nb[2]), "unchanged packed source bytes"); continue; }
                dequantize_row_mxfp4(reinterpret_cast<const block_mxfp4 *>(raw), decoded.data(), decoded.size());
                auto * sums = ggml_get_tensor(stats.get(), (std::string(tensor->name) + ".in_sum2").c_str());
                for (int c = 0; c < 256; ++c) importance_row[c] = static_cast<float *>(sums->data)[id * 256 + c] / (id + 1);
                if (tensor->type == GGML_TYPE_Q3_K) {
                    ggml_quantize_chunk(tensor->type, decoded.data(), reference.data(), 0, 256, 256, importance_row.data());
                    require(!std::memcmp(reference.data(), got, reference.size()), "original expert imatrix slice and exact Q3 bytes");
                } else {
                    quantize_row_q2_0_ref(decoded.data(), reinterpret_cast<block_q2_0 *>(reference.data()), decoded.size());
                    std::vector<float> baseline(decoded.size());
                    dequantize_row_q2_0(reinterpret_cast<const block_q2_0 *>(reference.data()), baseline.data(), baseline.size());
                    dequantize_row_q2_0(reinterpret_cast<const block_q2_0 *>(got), actual.data(), actual.size());
                    double before = 0, after = 0;
                    for (size_t i = 0; i < decoded.size(); ++i) {
                        const double a = baseline[i] - decoded[i], b = actual[i] - decoded[i];
                        before += importance_row[i % 256] * a * a;
                        after += importance_row[i % 256] * b * b;
                    }
                    require(after <= before + 1e-7, "weighted Q2 error exceeds baseline");
                    improved |= after < before * .99;
                }
            }
        }
        if (mode == 2) require(improved, "Q2 must use importance to improve reconstruction");
    }
}

static void inference(const std::string & path, const std::filesystem::path & directory, bool gpu) {
    auto fixture = std::filesystem::path(path);
    std::filesystem::create_directory(directory / "models");
    std::filesystem::copy_file(fixture.replace_extension(".routing.json"), directory / "models" / (std::filesystem::path(path).stem().string() + ".routing.json"), std::filesystem::copy_options::overwrite_existing);
    std::filesystem::current_path(directory);
    const auto base_path = std::filesystem::path(path);
    setenv("DSV4F_ENGRAM_DIR", std::filesystem::path(base_path).replace_extension(".engram").c_str(), 1);
    setenv("DSV4F_IMATRIX", std::filesystem::path(base_path).replace_extension(".imatrix.gguf").c_str(), 1);
    setenv("DSV4F_ADAPTIVE_PRUNING", "20", 1);
    setenv("DSV4F_RAM_FIT", "0", 1); env("DSV4F_RAM_BUDGET_MIB", 0);
    dsv4f_routing_init(path);
    auto p = llama_model_default_params(); p.n_gpu_layers = gpu ? 999 : 0; p.no_host = true; p.use_extra_bufts = false;
    p.no_alloc = true; p.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    const llama_model_tensor_buft_override overrides[] = {{"\\.ffn_(gate|up|down)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    p.tensor_buft_overrides = overrides;
    auto * model = dynamic_cast<llama_model_deepseek41 *>(llama_model_load_from_file(path.c_str(), p));
    require(model, "native fixture metadata");
    uint64_t other = 0, q3 = 0, q2 = 0;
    for (const auto & entry : model->weights) if (auto * t = entry.second) {
        if (t->type == GGML_TYPE_MXFP4) {
            q3 += ggml_row_size(GGML_TYPE_Q3_K, t->ne[0]) * t->ne[1] * t->ne[2];
            q2 += ggml_row_size(GGML_TYPE_Q2_0, t->ne[0]) * t->ne[1] * t->ne[2];
        } else other += ggml_nbytes(t);
    }
    llama_model_free(model);
    for (bool mixed : {false, true}) {
        setenv("DSV4F_IMATRIX", std::filesystem::path(base_path).replace_extension(".imatrix.gguf").c_str(), 1);
        setenv("DSV4F_ADAPTIVE_PRUNING", "20", 1);
        const uint64_t weight_mib = (other + (mixed ? (q3 + q2) / 2 : q3) + MiB - 1) / MiB;
        setenv("DSV4F_RAM_FIT", "1", 1); env("DSV4F_FIT_RESERVE_MIB", 1024 - weight_mib);
        env("DSV4F_RAM_BUDGET_MIB", 1024);
        dsv4f_routing_init(path); p.no_alloc = false;
        model = dynamic_cast<llama_model_deepseek41 *>(llama_model_load_from_file(path.c_str(), p));
        require(model, "native RAM fit model load");
        bool found_q3 = false, found_q2 = false;
        for (const auto & layer : model->tiers) {
            found_q3 |= layer[0].type == GGML_TYPE_Q3_K; found_q2 |= layer[0].type == GGML_TYPE_Q2_0;
        }
        require(found_q3 && found_q2 == mixed, "native fit graph formats");
        auto cp = llama_context_default_params(); cp.n_ctx = 128; cp.n_batch = 32; cp.n_ubatch = 32;
        cp.n_threads = cp.n_threads_batch = 4; cp.offload_kqv = gpu; cp.n_seq_max = 1;
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        auto * context = llama_init_from_model(model, cp); require(context, "fit context");
        std::vector<float> reference_logits;
        for (int first : {0, 8}) {
            const int n = first == 0 ? 8 : 1; auto batch = llama_batch_init(n, 0, 1); batch.n_tokens = n;
            for (int i = 0; i < n; ++i) { batch.token[i] = 2 + first + i; batch.pos[i] = first + i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1; }
            require(llama_decode(context, batch) == 0, "fit prefill/decode");
            for (int i = 0; i < n; ++i) for (int v = 0; v < llama_vocab_n_tokens(llama_model_get_vocab(model)); ++v)
                {const float value=llama_get_logits_ith(context,i)[v];require(std::isfinite(value), "finite fit logits");reference_logits.push_back(value);}
            llama_batch_free(batch);
        }
        require(!dsv4f_direct_weights_enabled(), "fit must never use evictable expert descriptors");
        std::map<std::string,std::vector<uint8_t>> reference_bytes;
        std::vector<std::vector<int32_t>> mappings;
        for(const auto & layer:model->tiers)mappings.push_back(layer[0].local);
        for(const auto & item:model->weights)if(item.second) {
            auto * tensor=item.second;
            auto & bytes=reference_bytes[item.first];bytes.resize(ggml_nbytes(tensor));
            ggml_backend_tensor_get(tensor,bytes.data(),0,bytes.size());
        }
        llama_free(context); llama_model_free(model);
        const auto output=(directory/(mixed?"export mixed model.gguf":"export q3 model.gguf")).string();
        dsv4f_export_fit(path,output,true);require(!std::filesystem::exists(output),"dry-run wrote model");
        dsv4f_export_fit(path,output,false);
        bool refused=false;try{dsv4f_export_fit(path,output,false);}catch(const std::exception &){refused=true;}
        require(refused,"export overwrote existing file");
        setenv("DSV4F_RAM_FIT","0",1);setenv("DSV4F_ADAPTIVE_PRUNING","0",1);
        setenv("DSV4F_IMATRIX","/missing-imatrix-not-needed-for-export-reload",1);
        for(bool tiered:{false,true}) {
            p.check_tensors=true;
            env("DSV4F_RAM_BUDGET_MIB",tiered?1024:0);env("DSV4F_RAM_CACHE_MIB",64);env("DSV4F_RAM_PRELOAD",1);
            dsv4f_routing_init(output);
            model=dynamic_cast<llama_model_deepseek41 *>(llama_model_load_from_file(output.c_str(),p));
            require(model,"load exported model without history or imatrix");
            for(size_t l=0;l<model->tiers.size();++l)require(model->tiers[l][0].local==mappings[l],"export changed global-to-packed expert IDs");
            for(const auto & item:model->weights)if(item.second) {
                const auto & expected=reference_bytes.at(item.first);std::vector<uint8_t> got(ggml_nbytes(item.second));
                ggml_backend_tensor_get(item.second,got.data(),0,got.size());require(got==expected,"export tensor bytes differ from live fit model");
            }
            context=llama_init_from_model(model,cp);require(context,"exported model context");
            if(tiered)require(!dsv4f_preload_experts().budget_limited,"exported weights must all fit RAM cache");
            size_t cursor=0;
            for(int first:{0,8}) {
                const int n=first==0?8:1;auto batch=llama_batch_init(n,0,1);batch.n_tokens=n;
                for(int i=0;i<n;++i){batch.token[i]=2+first+i;batch.pos[i]=first+i;batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;batch.logits[i]=1;}
                require(llama_decode(context,batch)==0,"exported model prefill/decode");
                for(int i=0;i<n;++i)for(int v=0;v<llama_vocab_n_tokens(llama_model_get_vocab(model));++v)
                    require(std::abs(llama_get_logits_ith(context,i)[v]-reference_logits.at(cursor++))<2e-4f,"export changed inference logits");
                llama_batch_free(batch);
            }
            require(cursor==reference_logits.size(),"exported logit count");
            llama_free(context);llama_model_free(model);
        }
    }
}
int main(int argc, char ** argv) {
    try {
        char temporary[] = "./dsv4f-resident-fit-XXXXXX";
        require(mkdtemp(temporary), "temporary directory");
        const auto directory = std::filesystem::absolute(temporary), cwd = std::filesystem::current_path();
        setenv("DSV4F_RAM_FIT", "1", 1); setenv("DSV4F_ADAPTIVE_ROUTING", "0", 1); setenv("DSV4F_CPU_THREADS", "4", 1);
        setenv("DSV4F_MTP", "0", 1); setenv("DSV4F_RAM_RESERVE_MIB", "0", 1);
        ggml_backend_load_all();
        if (argc > 2 && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            std::filesystem::remove_all(directory);
            std::puts("SKIP: GPU device is unavailable"); return 77;
        }
        if (argc > 1) inference(std::filesystem::absolute(argv[1]).string(), directory, argc > 2);
        else conversion(directory);
        std::filesystem::current_path(cwd); std::filesystem::remove_all(directory);
        std::puts("resident fit: budget, pruning, original imatrix IDs, resident load and inference PASS");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
