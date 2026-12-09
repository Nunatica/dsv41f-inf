#include "dsv4f-prefill.cuh"
#include "dsv4f-service.cuh"
#include "../ggml-dsv4f-prefill.h"
#include "../ggml-backend-moe-cache.h"
#include "mmq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "dsv4f-v41.cuh"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <future>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
bool grouped_host_leases() {
    static const bool value=[] {
        const char * v=std::getenv("DSV4F_PREFILL_GROUP_LEASE");
        if(!v || !std::strcmp(v,"1"))return true;
        if(!std::strcmp(v,"0"))return false;
        throw std::runtime_error("DSV4F_PREFILL_GROUP_LEASE must be 0 or 1");
    }();
    return value;
}
bool batched_host_reads() {
    static const bool value=[] {
        const char * v=std::getenv("DSV4F_PREFILL_BATCH_IO");
        if(!v || !std::strcmp(v,"1"))return true;
        if(!std::strcmp(v,"0"))return false;
        throw std::runtime_error("DSV4F_PREFILL_BATCH_IO must be 0 or 1");
    }();
    return value;
}
bool scan_host_reads() {
    if(ggml_dsv4f_host_weights.resident_many)return true;
    static const bool value=[] {
        const char * v=std::getenv("DSV4F_PREFILL_SCAN_CACHE");
        if(!v || !std::strcmp(v,"0"))return false;
        if(!std::strcmp(v,"1"))return true;
        throw std::runtime_error("DSV4F_PREFILL_SCAN_CACHE must be 0 or 1");
    }();
    return value;
}
bool pipelined_host_reads() {
    static const int mode=[] {
        const char * v=std::getenv("DSV4F_PREFILL_IO_PIPELINE");
        if(!v)return -1;
        if(!std::strcmp(v,"0"))return 0;
        if(!std::strcmp(v,"1"))return 1;
        throw std::runtime_error("DSV4F_PREFILL_IO_PIPELINE must be 0 or 1");
    }();
    return mode<0?ggml_dsv4f_host_weights.resident_many!=nullptr:mode!=0;
}

bool pinned_staging_enabled() {
    const char * v=std::getenv("DSV4F_PREFILL_PINNED_STAGING");
    if(!v || !std::strcmp(v,"0"))return false;
    if(!std::strcmp(v,"1"))return true;
    throw std::runtime_error("DSV4F_PREFILL_PINNED_STAGING must be 0 or 1");
}

struct pinned_host_slot {
    char * data=nullptr;
    std::mutex mutex;
    std::condition_variable available;
    bool busy=false;
    void take() {
        std::unique_lock<std::mutex> lock(mutex);
        available.wait(lock,[&]{return !busy;});busy=true;
    }
    void release() {
        {std::lock_guard<std::mutex> lock(mutex);busy=false;}
        available.notify_one();
    }
};

// Unconsumed jobs own only RAM leases. Their cleanup never calls HIP/CUDA,
// including when a worker exception or graph teardown abandons a future.
struct prepared_host_reads {
    void (*release)(const void *);
    std::vector<const void *> pointers,held,packed;
    std::function<void()> recycle;
    explicit prepared_host_reads(void (*r)(const void *)):release(r){}
    ~prepared_host_reads(){for(const void * p:held)release(p);if(recycle)recycle();}
};
class prefill_io_worker {
    using task=std::packaged_task<std::unique_ptr<prepared_host_reads>()>;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<task> queue;
    bool stopping=false;
    std::thread worker;
public:
    prefill_io_worker():worker([this] {
        for(;;) {
            task work;
            {std::unique_lock<std::mutex> lock(mutex);ready.wait(lock,[&]{return stopping || !queue.empty();});
                if(queue.empty())return;work=std::move(queue.front());queue.pop_front();}
            work();
        }
    }){}
    ~prefill_io_worker(){
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}ready.notify_all();worker.join();
    }
    auto stage(std::future<std::unique_ptr<prepared_host_reads>> reads,
               std::vector<size_t> sizes,
               std::function<void(prepared_host_reads &,const std::vector<size_t> &)> pack) {
        task work([reads=std::move(reads),sizes=std::move(sizes),pack=std::move(pack)]() mutable {
            auto result=reads.get();pack(*result,sizes);return result;
        });
        auto future=work.get_future();
        {std::lock_guard<std::mutex> lock(mutex);queue.push_back(std::move(work));}
        ready.notify_one();return future;
    }
    auto submit(std::vector<const void *> pointers,std::vector<size_t> sizes,
                std::function<void(prepared_host_reads &,const std::vector<size_t> &)> pack={}) {
        const auto acquire=scan_host_reads() && ggml_dsv4f_host_weights.acquire_prefill?
            ggml_dsv4f_host_weights.acquire_prefill:ggml_dsv4f_host_weights.acquire_many;
        const auto release=ggml_dsv4f_host_weights.release;
        task work([p=std::move(pointers),n=std::move(sizes),acquire,release,pack=std::move(pack)]() mutable {
            auto result=std::make_unique<prepared_host_reads>(release);
            result->pointers=std::move(p);result->held.resize(result->pointers.size());
            try{acquire(result->pointers.data(),n.data(),result->held.data(),result->pointers.size());}
            catch(...){result->held.clear();throw;}
            if(pack)pack(*result,n);
            return result;
        });
        auto future=work.get_future();
        {std::lock_guard<std::mutex> lock(mutex);queue.push_back(std::move(work));}ready.notify_one();return future;
    }
};

// Keep direct-RAM entries alive until every H2D in a prefill group has consumed
// them. The legacy path synchronizes and releases after each expert/plane. The
// grouped path queues one host callback after the group's ready event, removing
// dozens of host-side stream synchronizations without weakening cache leases.
class prefill_host_leases {
    struct retired {
        void (*release)(const void *);
        std::vector<const void *> pointers;
        std::function<void()> recycle;
    };
    bool grouped;
    cudaStream_t copy;
    void (*release_fn)(const void *)=ggml_dsv4f_host_weights.release;
    std::vector<const void *> held;
    std::vector<const void *> prepared,data;
    std::function<void()> recycle;
    static void release_callback(void * opaque) {
        std::unique_ptr<retired> batch((retired *)opaque);
        for(const void * p:batch->pointers)batch->release(p);
        if(batch->recycle)batch->recycle();
    }
    void release_now() {
        for(const void * p:held)release_fn(p);
        held.clear();
    }
public:
    explicit prefill_host_leases(bool enable,cudaStream_t stream,size_t capacity):grouped(enable),copy(stream) {
        if(ggml_dsv4f_host_weights.acquire)held.reserve(capacity);
    }
    prefill_host_leases(const prefill_host_leases &)=delete;
    prefill_host_leases & operator=(const prefill_host_leases &)=delete;
    ~prefill_host_leases(){
        // An acquire/allocation exception must not unpin sources of already
        // queued copies. Normal retirement transfers ownership to the callback.
        if(!held.empty() || recycle){CUDA_CHECK(cudaStreamSynchronize(copy));release_now();if(recycle)recycle();}
    }
    void prepare(const std::vector<const void *> & pointers,const std::vector<size_t> & sizes) {
        GGML_ASSERT(grouped && held.empty() && ggml_dsv4f_host_weights.acquire_many);
        prepared=pointers;held.resize(pointers.size());
        const auto acquire=scan_host_reads() && ggml_dsv4f_host_weights.acquire_prefill?
            ggml_dsv4f_host_weights.acquire_prefill:ggml_dsv4f_host_weights.acquire_many;
        try{acquire(pointers.data(),sizes.data(),held.data(),pointers.size());}
        catch(...){held.clear();prepared.clear();throw;}
        data=held;
    }
    void adopt(std::unique_ptr<prepared_host_reads> reads) {
        GGML_ASSERT(grouped && held.empty() && release_fn==reads->release);
        prepared=std::move(reads->pointers);held=std::move(reads->held);
        reads->held.clear();
        data=reads->packed.empty()?held:std::move(reads->packed);
        recycle=std::move(reads->recycle);
    }
    const void * acquire(const void * p,size_t n) {
        if(!prepared.empty()) {
            const auto it=std::find(prepared.begin(),prepared.end(),p);
            GGML_ASSERT(it!=prepared.end());return data[size_t(it-prepared.begin())];
        }
        if(!ggml_dsv4f_host_weights.acquire)return p;
        const void * actual=ggml_dsv4f_host_weights.acquire(p,n);
        GGML_ASSERT(release_fn);held.push_back(actual);return actual;
    }
    void copied(cudaStream_t stream) {
        if(held.empty() || grouped)return;
        CUDA_CHECK(cudaStreamSynchronize(stream));release_now();
    }
    void retire(cudaStream_t stream) {
        if(held.empty() && !recycle)return;
        if(!grouped){CUDA_CHECK(cudaStreamSynchronize(stream));release_now();return;}
        auto batch=std::make_unique<retired>();batch->release=release_fn;batch->pointers=std::move(held);batch->recycle=std::move(recycle);
        auto * raw=batch.release();
        const auto status=cudaLaunchHostFunc(stream,release_callback,raw);
        if(status!=cudaSuccess){CUDA_CHECK(cudaStreamSynchronize(stream));release_callback(raw);CUDA_CHECK(status);}
    }
};

struct prefill_state {
    int device;
    cudaStream_t copy = nullptr;
    cudaEvent_t ready[2] = {}, used[2] = {};
    cudaEvent_t done = nullptr;
    bool pending = false;
    int32_t * host = nullptr;
    size_t capacity = 0;
    bool announced = false;
    std::unique_ptr<prefill_io_worker> reader,packer;
    pinned_host_slot staging[2];
    size_t staging_capacity=0;
    bool reserve_staging(size_t bytes) {
        // The entire ring stays bounded even with an unusually large group.
        if(bytes>size_t(512)*1024*1024)return false;
        if(bytes<=staging_capacity)return true;
        // Layer entry synchronized all prior consumers. No reader tasks remain.
        for(auto & slot:staging){if(slot.data)CUDA_CHECK(cudaFreeHost(slot.data));slot.data=nullptr;}
        staging_capacity=0;
        auto release=ggml_dsv4f_host_weights.release_runtime;
        void * token=nullptr;
        if(ggml_dsv4f_host_weights.reserve_runtime) {
            token=ggml_dsv4f_host_weights.reserve_runtime(2*bytes);
            if(!token)return false;
        }
        struct reservation_guard {
            void * token;void (*release)(void *);
            ~reservation_guard(){if(token)release(token);}
        } reservation{token,release};
        for(auto & slot:staging) {
            const auto status=cudaMallocHost((void **)&slot.data,bytes);
            if(status!=cudaSuccess) {
                (void)cudaGetLastError();
                for(auto & allocated:staging){if(allocated.data)CUDA_CHECK(cudaFreeHost(allocated.data));allocated.data=nullptr;}
                return false;
            }
            // Populate before releasing the reservation so RSS replaces it.
            std::memset(slot.data,0,bytes);
        }
        staging_capacity=bytes;
        std::fprintf(stderr,"[dsv4f-prefill-pinned] ring=2 slot_mib=%.2f total_mib=%.2f\n",bytes/1048576.,2*bytes/1048576.);
        return true;
    }
    explicit prefill_state(int dev) : device(dev) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming));
        }
    }
    ~prefill_state() {
        reader.reset();
        packer.reset();
        ggml_cuda_set_device(device);
        if (pending) CUDA_CHECK(cudaEventSynchronize(done));
        CUDA_CHECK(cudaStreamSynchronize(copy));
        for (int i = 0; i < 2; ++i) {
            CUDA_CHECK(cudaEventDestroy(ready[i]));
            CUDA_CHECK(cudaEventDestroy(used[i]));
        }
        CUDA_CHECK(cudaStreamDestroy(copy));
        CUDA_CHECK(cudaEventDestroy(done));
        if (host) CUDA_CHECK(cudaFreeHost(host));
        for(auto & slot:staging)if(slot.data)CUDA_CHECK(cudaFreeHost(slot.data));
    }
    void reserve(size_t count) {
        if (count <= capacity) return;
        if (host) CUDA_CHECK(cudaFreeHost(host));
        CUDA_CHECK(cudaMallocHost((void **) &host, count * sizeof(int32_t)));
        capacity = count;
    }
};

__global__ void activate(float * gate, const float * up, int64_t begin, int64_t count, float limit) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) gate[begin+i] = ggml_cuda_op_swiglu_clamp_single(gate[begin+i], up[begin+i], limit);
}

__global__ void combine(const float * sorted, const int32_t * inverse, const float * weights,
                        float * out, int ne, int nk, int nt, int ws1, int ws2) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= int64_t(ne) * nt) return;
    const int t = i / ne, e = i % ne;
    float sum = 0;
    // Keep the original selected-expert order, independent of staging order.
    for (int j = 0; j < nk; ++j) { const float w=weights[t*ws2+j*ws1]; if(w!=0)sum += sorted[int64_t(inverse[t*nk+j])*ne+e] * w; }
    out[i] = sum;
}

void product(ggml_backend_cuda_context & ctx, const void * w, const void * q, float * out,
             const int32_t * identity, const int32_t * bounds, int experts, int max_rows,
             int total_rows, int cols, int rows, size_t stride, ggml_type type,
             const char * const * expert_ptrs = nullptr, size_t expert_offset = 0) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    int best = 0, tiles = INT_MAX;
    for (int j = 8; j <= 128 && tiles > 1; j += 8) {
        const auto config = ggml_cuda_mmq_get_config(type, j, false, cc, GGML_PREC_Q8);
        if (config.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(config, cc) > ggml_cuda_info().devices[ctx.device].smpbo) continue;
        const int n = (max_rows + j - 1) / j;
        if (n < tiles) { tiles = n; best = j; }
    }
    GGML_ASSERT(best > 0);
    const mmq_args args = {
        (const char *) w, type, (const int *) q, identity, bounds, out, nullptr,
        cols, rows, total_rows, int64_t(ggml_row_size(type,cols)/ggml_type_size(type)), total_rows, rows,
        experts, experts, int64_t(stride / ggml_type_size(type)), 0, 0,
        1, 1, 0, 0, 0, max_rows, best, expert_ptrs, expert_offset
    };
    switch(type) {
        case GGML_TYPE_MXFP4: mul_mat_q_case<GGML_TYPE_MXFP4,GGML_PREC_Q8>(ctx,args,ctx.stream());break;
        case GGML_TYPE_Q3_K: mul_mat_q_case<GGML_TYPE_Q3_K,GGML_PREC_Q8>(ctx,args,ctx.stream());break;
        case GGML_TYPE_Q2_0: mul_mat_q_case<GGML_TYPE_Q2_0,GGML_PREC_Q8>(ctx,args,ctx.stream());break;
        default:GGML_ABORT("unsupported streamed expert type");
    }
}
}

bool ggml_cuda_dsv4f_prefill_supported(const ggml_tensor * n) {
    const char * stream = std::getenv("DSV4F_PREFILL_STREAM");
    if (stream && std::atoi(stream) == 0) return false;
    if (n->op != GGML_OP_CUSTOM || n->op_params[9] != GGML_DSV4F_MOE_TAG || n->op_params[11] != 1) return false;
    const auto * x = n->src[0], * ids = n->src[1], * weights = n->src[2];
    const auto * g = n->src[3], * u = n->src[4], * d = n->src[5];
    if (!x || !ids || !weights || !g || !u || !d || !n->src[6]) return false;
    const int cc = ggml_cuda_info().devices[0].cc;
    // The initial path keeps the target's native MXFP4 + Q8_1 arithmetic.
    return x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && weights->type == GGML_TYPE_F32 &&
        x->ne[1] >= 32 && x->ne[2] == 1 && x->ne[3] == 1 && ids->ne[0] > 0 && ids->ne[0] <= 64 &&
        ids->ne[1] == x->ne[1] && weights->ne[0] == 1 && weights->ne[1] == ids->ne[0] && weights->ne[2] == x->ne[1] &&
        ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(weights) &&
        (g->type == GGML_TYPE_MXFP4 || g->type == GGML_TYPE_Q3_K || g->type == GGML_TYPE_Q2_0 || g->type == GGML_TYPE_PTQ1_0) && u->type == g->type && d->type == g->type &&
        !g->extra && !u->extra && !d->extra && ggml_is_contiguous(g) && ggml_is_contiguous(u) && ggml_is_contiguous(d) &&
        ggml_are_same_shape(g, u) && g->ne[0] == x->ne[0] && d->ne[0] == g->ne[1] && d->ne[1] == g->ne[0] &&
        d->ne[2] == g->ne[2] && g->ne[2] > 0 && g->ne[2] <= 1024 && g->ne[3] == 1 && d->ne[3] == 1 &&
        g->ne[0] % 256 == 0 && g->ne[1] % 256 == 0 &&
        g->buffer && u->buffer && d->buffer && ggml_backend_buffer_is_host(g->buffer) &&
        ggml_backend_buffer_is_host(u->buffer) && ggml_backend_buffer_is_host(d->buffer) &&
        !blackwell_mma_available(cc) && ggml_cuda_should_use_mmq(g->type==GGML_TYPE_PTQ1_0?GGML_TYPE_Q2_0:g->type, cc, x->ne[1], g->ne[2]);
}

void ggml_cuda_dsv4f_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    GGML_ASSERT(ggml_cuda_dsv4f_prefill_supported(node));
    const auto * x = node->src[0], * ids = node->src[1], * weights = node->src[2];
    const auto * g = node->src[3], * u = node->src[4], * d = node->src[5];
    const int nt = x->ne[1], ne = x->ne[0], nf = g->ne[1], nk = ids->ne[0], nex = g->ne[2], nr = nt*nk;
    const int group = node->op_params[12];
    const ggml_type stage_type=g->type==GGML_TYPE_PTQ1_0?GGML_TYPE_Q2_0:g->type;
    const ggml_dsv4f_prefill_layout layout(g, u, d, nr, group);
    GGML_ASSERT(ggml_nbytes(node->src[6]) >= layout.size);
    char * scratch = (char *) node->src[6]->data;
    auto * gate = (float *) (scratch+layout.gate), * up = (float *) (scratch+layout.up);
    auto * down = (float *) (scratch+layout.down);
    void * xq = scratch+layout.xq, * hq = scratch+layout.hq;
    auto * inverse = (int32_t *) (scratch+layout.inverse), * identity = (int32_t *) (scratch+layout.identity);
    auto * bounds = (int32_t *) (scratch+layout.bounds);
    if (!ctx.dsv4f_prefill) ctx.dsv4f_prefill = std::make_shared<prefill_state>(ctx.device);
    auto & state = *static_cast<prefill_state *>(ctx.dsv4f_prefill.get());
    if (!state.announced) {
        std::fprintf(stderr, "[dsv4f-prefill] streamed %s group=%d ring=2 scratch=%.2f MiB host_lease=%s batch_io=%d\n", ggml_type_name(g->type), group, layout.size/1048576., grouped_host_leases()?"group":"plane",int(batched_host_reads() && grouped_host_leases() && ggml_dsv4f_host_weights.acquire_many));
        state.announced = true;
    }
    const auto start = std::chrono::steady_clock::now();
    // This also retires the previous layer's metadata reads and both staging
    // slots before the pinned plan and events are reused.
    if (state.pending) CUDA_CHECK(cudaEventSynchronize(state.done));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    state.reserve(4*size_t(nr) + 128 + nex + 1);
    int32_t * hids = state.host, * hinv = hids+nr, * hidentity = hinv+nr, * hbounds = hidentity+nr+128;
    float * hweights=reinterpret_cast<float*>(hbounds+nex+1);
    CUDA_CHECK(cudaMemcpyAsync(hweights,weights->data,nr*sizeof(float),cudaMemcpyDeviceToHost,ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(hids, ids->data, nr*sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    std::vector<int> counts(nex, 0), active;
    for (int i = 0; i < nr; ++i) { GGML_ASSERT(hids[i] >= 0 && hids[i] < nex); if(hweights[i]!=0)++counts[hids[i]]; }
    for (int e = 0; e < nex; ++e) if (counts[e]) active.push_back(e);
    ggml_dsv4f_prefill_cache_plan cache_plan;
    const char * cache_env = std::getenv("DSV4F_PREFILL_CACHE");
    const char * min_env = std::getenv("DSV4F_PREFILL_CACHE_MIN_TOKENS");
    const int min_tokens = min_env ? std::max(1, std::atoi(min_env)) : 4096;
    const bool cached = (ggml_dsv4f_host_weights.resident_many || (cache_env && std::atoi(cache_env) != 0 && nt >= min_tokens)) && ctx.device == 0 &&
        ggml_dsv4f_prefill_cache_begin(g, u, d, nk, group, active, cache_plan);
    const bool direct_cache=cached && g->type!=GGML_TYPE_PTQ1_0;
    auto ** expert_ptrs = (const char **) (scratch+layout.expert_ptrs);
    if (cached) {
        // Synchronous metadata copy: vector storage may be destroyed on return.
        CUDA_CHECK(cudaMemcpy(expert_ptrs, cache_plan.experts.data(), active.size()*sizeof(char *), cudaMemcpyHostToDevice));
        static bool announced_cache = false;
        if (!announced_cache) {
            std::fprintf(stderr, "[dsv4f-prefill-cache] enabled min_tokens=%d hits=%d borrowed=%d direct MMQ pointers\n",
                         min_tokens, cache_plan.hits, cache_plan.borrowed);
            announced_cache = true;
        }
    }
    hbounds[0] = 0;
    for (size_t i = 0; i < active.size(); ++i) hbounds[i+1] = hbounds[i]+counts[active[i]];
    std::vector<int> cursor(nex);
    for (size_t e = 0; e < active.size(); ++e) cursor[active[e]] = hbounds[e];
    for (int i = 0; i < nr; ++i) hinv[i] = hweights[i]!=0?cursor[hids[i]]++:-1;
    std::iota(hidentity, hidentity+nr+128, 0);
    CUDA_CHECK(cudaMemcpyAsync(inverse, hinv, nr*sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(identity, hidentity, (nr+128)*sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(bounds, hbounds, (active.size()+1)*sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    quantize_scatter_mmq_q8_1_cuda((const float *) x->data, inverse, xq, stage_type, ne, ne,
                                 GGML_PAD(ne, 512), nt, nr, nk, ctx.stream());
    float limit;
    std::memcpy(&limit, &node->op_params[8], sizeof(limit));
    const int groups = (active.size()+group-1)/group;
    uint64_t copied = 0;
    const bool pipeline=pipelined_host_reads() && batched_host_reads() && grouped_host_leases() &&
        ggml_dsv4f_host_weights.acquire_many;
    const bool pinned=pipeline && pinned_staging_enabled() &&
        state.reserve_staging(size_t(group)*(g->nb[2]+u->nb[2]+d->nb[2]));
    if(pipeline && !state.reader)state.reader=std::make_unique<prefill_io_worker>();
    if(pinned && !state.packer)state.packer=std::make_unique<prefill_io_worker>();
    using prepared_future=std::future<std::unique_ptr<prepared_host_reads>>;
    std::vector<prepared_future> prepared(groups);
    struct pending_reads_guard {
        std::vector<prepared_future> & jobs;
        ~pending_reads_guard(){for(auto & job:jobs)if(job.valid())job.wait();}
    } pending_reads{prepared};
    auto requests=[&](int gi,std::vector<const void *> & pointers,std::vector<size_t> & sizes) {
        const int first=gi*group,count=std::min(group,int(active.size())-first);
        pointers.reserve(3*size_t(count));sizes.reserve(3*size_t(count));
        auto append=[&](const ggml_tensor * tensor,int j) {
            if(cached && cache_plan.resident[first+j])return;
            pointers.push_back((const char*)tensor->data+size_t(active[first+j])*tensor->nb[2]);
            sizes.push_back(tensor->nb[2]);
        };
        if(pinned && cached) {
            // Match the cache's gate/up/down layout for one DMA per expert.
            for(int j=0;j<count;++j)for(const auto * tensor:{g,u,d})append(tensor,j);
        } else {
            for(const auto * tensor:{g,u,d})for(int j=0;j<count;++j)append(tensor,j);
        }
    };
    auto submit=[&](int gi) {
        std::vector<const void *> pointers;std::vector<size_t> sizes;requests(gi,pointers,sizes);
        std::function<void(prepared_host_reads &,const std::vector<size_t> &)> pack;
        if(pinned) {
            auto * slot=&state.staging[gi%2];
            pack=[slot](prepared_host_reads & reads,const std::vector<size_t> & sizes) {
                slot->take();
                // Ownership follows the prepared job, then the H2D callback.
                reads.recycle=[slot]{slot->release();};
                reads.packed.resize(reads.held.size());
                size_t at=0;
                for(size_t i=0;i<reads.held.size();++i) {
                    reads.packed[i]=slot->data+at;
                    std::memcpy(slot->data+at,reads.held[i],sizes[i]);at+=sizes[i];
                }
                for(const void * p:reads.held)reads.release(p);
                reads.held.clear();
            };
        }
        if(pinned) {
            auto reads=state.reader->submit(std::move(pointers),sizes);
            prepared[gi]=state.packer->stage(std::move(reads),std::move(sizes),std::move(pack));
        } else prepared[gi]=state.reader->submit(std::move(pointers),std::move(sizes));
    };
    if(pipeline)for(int gi=0;gi<std::min(2,groups);++gi)submit(gi);
    auto upload = [&](int gi) {
        const int slot = gi%2, first = gi*group, count = std::min(group, int(active.size())-first);
        char * stage = scratch+layout.stage+slot*layout.stage_stride;
        if (gi >= 2) CUDA_CHECK(cudaStreamWaitEvent(state.copy, state.used[slot], 0));
        prefill_host_leases leases(grouped_host_leases(),state.copy,3*size_t(count));
        if(batched_host_reads() && grouped_host_leases() && ggml_dsv4f_host_weights.acquire_many) {
            if(pipeline)leases.adopt(prepared[gi].get());
            else {
                std::vector<const void *> pointers;std::vector<size_t> sizes;requests(gi,pointers,sizes);
                leases.prepare(pointers,sizes);
            }
        }
        if (cached) {
            for (int j = 0; j < count; ++j) {
                if (cache_plan.resident[first+j]) continue;
                char * target = const_cast<char *>(cache_plan.experts[first+j]);
                const int expert = active[first+j];
                const void * gl=leases.acquire((const char*)g->data+expert*g->nb[2],g->nb[2]);
                const void * ul=leases.acquire((const char*)u->data+expert*u->nb[2],u->nb[2]);
                const void * dl=leases.acquire((const char*)d->data+expert*d->nb[2],d->nb[2]);
                if(pinned && cache_plan.up_offset==g->nb[2] &&
                   cache_plan.down_offset==g->nb[2]+u->nb[2]) {
                    GGML_ASSERT((const char *)ul==(const char *)gl+g->nb[2] &&
                                (const char *)dl==(const char *)ul+u->nb[2]);
                    CUDA_CHECK(cudaMemcpyAsync(target,gl,g->nb[2]+u->nb[2]+d->nb[2],
                                               cudaMemcpyHostToDevice,state.copy));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(target, gl,
                        g->nb[2], cudaMemcpyHostToDevice, state.copy));
                    CUDA_CHECK(cudaMemcpyAsync(target+cache_plan.up_offset, ul,
                        u->nb[2], cudaMemcpyHostToDevice, state.copy));
                    CUDA_CHECK(cudaMemcpyAsync(target+cache_plan.down_offset, dl,
                        d->nb[2], cudaMemcpyHostToDevice, state.copy));
                }
                leases.copied(state.copy);
                copied += g->nb[2]+u->nb[2]+d->nb[2];
            }
            // Keep PTQ in its native cache representation for decode, and
            // expand to the existing Q2 MMQ staging ring entirely on device.
            if(!direct_cache) {
                size_t stage_offset=0;
                for(const auto * tensor:{g,u,d}) {
                    const size_t source_offset=tensor==g?0:tensor==u?cache_plan.up_offset:cache_plan.down_offset;
                    const size_t bytes=ggml_dsv4f_prefill_layout::stage_bytes(tensor);
                    const int64_t nb=ggml_nelements(tensor)/tensor->ne[2]/128;
                    for(int j=0;j<count;++j) {
                        const auto * source=(const uint8_t *)cache_plan.experts[first+j]+source_offset;
                        dsv4f_ptq_to_q2<<<(nb*32+255)/256,256,0,state.copy>>>(source,(block_q2_0 *)(stage+stage_offset+j*bytes),nb);
                        CUDA_CHECK(cudaGetLastError());
                    }
                    stage_offset+=group*bytes;
                }
            }
            CUDA_CHECK(cudaEventRecord(state.ready[slot], state.copy));
            leases.retire(state.copy);
            return;
        }
        const ggml_tensor * tensors[] = {g, u, d};
        size_t offset = 0;
        for (const auto * tensor : tensors) {
            if(tensor->type==GGML_TYPE_PTQ1_0) {
                const size_t ds=ggml_dsv4f_prefill_layout::stage_bytes(tensor);
                char * temporary=scratch+layout.transcode+slot*group*std::max({g->nb[2],u->nb[2],d->nb[2]});
                for(int j=0;j<count;++j) {
                    const void * data=leases.acquire((const char*)tensor->data+active[first+j]*tensor->nb[2],tensor->nb[2]);
                    CUDA_CHECK(cudaMemcpyAsync(temporary,data,tensor->nb[2],cudaMemcpyHostToDevice,state.copy));
                    leases.copied(state.copy);
                    const int64_t nb=ggml_nelements(tensor)/tensor->ne[2]/128;
                    dsv4f_ptq_to_q2<<<(nb*32+255)/256,256,0,state.copy>>>((const uint8_t*)temporary,(block_q2_0*)(stage+offset+j*ds),nb);
                    CUDA_CHECK(cudaGetLastError());copied+=tensor->nb[2];
                }
                offset+=group*ds;continue;
            }
            // Coalesce adjacent selected experts within this group's plane.
            for (int j = 0; j < count;) {
                int end = j+1;
                while (!ggml_dsv4f_host_weights.acquire && end < count && active[first+end] == active[first+end-1]+1) ++end;
                const size_t bytes = (end-j)*tensor->nb[2];
                const void * data=leases.acquire((const char*)tensor->data+active[first+j]*tensor->nb[2],bytes);
                CUDA_CHECK(cudaMemcpyAsync(stage+offset+j*tensor->nb[2],
                    data, bytes, cudaMemcpyHostToDevice, state.copy));
                leases.copied(state.copy);
                copied += bytes;
                j = end;
            }
            offset += group*tensor->nb[2];
        }
        CUDA_CHECK(cudaEventRecord(state.ready[slot], state.copy));
        leases.retire(state.copy);
    };
    // Queue a complete ring before launching consumers. A slot is only reused
    // after its previous consumer has recorded used, avoiding a future-event wait.
    // The worker stays one group ahead of uploads. It never touches GPU APIs.
    // Start consumers after the first group, letting group 1's disk read run
    // concurrently with group 0's compute rather than delaying both consumers.
    for (int gi = 0; gi < std::min(pipeline?1:2, groups); ++gi) upload(gi);
    for (int gi = 0; gi < groups; ++gi) {
        const int slot = gi%2, first = gi*group, count = std::min(group, int(active.size())-first);
        const int r0 = hbounds[first], rows = hbounds[first+count]-r0;
        int max_rows = 0;
        for (int j = 0; j < count; ++j) max_rows = std::max(max_rows, counts[active[first+j]]);
        const char * stage = scratch+layout.stage+slot*layout.stage_stride;
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), state.ready[slot], 0));
        product(ctx, stage, xq, gate, identity, bounds+first, count, max_rows, nr, ne, nf, layout.gbytes, g->type==GGML_TYPE_PTQ1_0?GGML_TYPE_Q2_0:g->type, direct_cache ? expert_ptrs+first : nullptr);
        product(ctx, stage+group*layout.gbytes, xq, up, identity, bounds+first, count, max_rows, nr, ne, nf, layout.ubytes, u->type==GGML_TYPE_PTQ1_0?GGML_TYPE_Q2_0:u->type, direct_cache ? expert_ptrs+first : nullptr, cache_plan.up_offset);
        activate<<<(int64_t(rows)*nf+255)/256, 256, 0, ctx.stream()>>>(gate, up, int64_t(r0)*nf, int64_t(rows)*nf, limit);
        // MMQ stores [K block][sorted row], not independent row-major byte
        // strings. Scatter this group's hidden rows using the full-layer row
        // stride so downstream MMQ can use the global expert bounds.
        quantize_scatter_mmq_q8_1_cuda(gate+int64_t(r0)*nf, identity+r0, hq, stage_type,
                                     nf, nf, GGML_PAD(nf, 512), rows, nr, 1, ctx.stream());
        product(ctx, stage+group*(layout.gbytes+layout.ubytes), hq, down, identity, bounds+first,
                count, max_rows, nr, nf, ne, layout.dbytes, d->type==GGML_TYPE_PTQ1_0?GGML_TYPE_Q2_0:d->type, direct_cache ? expert_ptrs+first : nullptr, cache_plan.down_offset);
        CUDA_CHECK(cudaEventRecord(state.used[slot], ctx.stream()));
        if(pipeline) {
            if(gi+2<groups)submit(gi+2);
            if(gi+1<groups)upload(gi+1);
        } else if (gi+2 < groups) upload(gi+2);
    }
    combine<<<(int64_t(ne)*nt+255)/256, 256, 0, ctx.stream()>>>(down, inverse, (const float *) weights->data,
        (float *) node->data, ne, nk, nt, weights->nb[1]/sizeof(float), weights->nb[2]/sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(state.done, ctx.stream()));
    state.pending = true;
    if (cached) ggml_dsv4f_prefill_cache_end(ctx.stream());
    static const bool ram_stats=[] {const char * v=std::getenv("DSV4F_PREFILL_RAM_STATS");return v && !std::strcmp(v,"1");}();
    if(ram_stats && ggml_dsv4f_host_weights.statistics) {
        ggml_dsv4f_host_weights_stats s{};ggml_dsv4f_host_weights.statistics(&s);
        std::fprintf(stderr,"[dsv4f-ram-prefill] layer=%s tokens=%d reads=%llu read_bytes=%llu evictions=%llu transient_reads=%llu transient_read_bytes=%llu resident_bytes=%llu transient_bytes=%llu scan=%d io_requests=%llu io_bytes=%llu merged_planes=%llu pipeline=%d\n",
            g->name,nt,(unsigned long long)s.reads,(unsigned long long)s.read_bytes,(unsigned long long)s.evictions,
            (unsigned long long)s.transient_reads,(unsigned long long)s.transient_read_bytes,
            (unsigned long long)s.resident_bytes,(unsigned long long)s.transient_bytes,int(scan_host_reads()),
            (unsigned long long)s.prefill_io_requests,(unsigned long long)s.prefill_io_bytes,
            (unsigned long long)s.prefill_merged_planes,int(pipeline));
    }
    if (std::getenv("DSV4F_PREFILL_PROFILE")) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr, "[dsv4f-prefill] layer=%s tokens=%d experts=%zu groups=%d h2d_mib=%.2f wall_ms=%.3f cache=%d hits=%d borrowed=%d\n",
                     g->name, nt, active.size(), groups, copied/1048576., ms, cached, cache_plan.hits, cache_plan.borrowed);
    }
}
