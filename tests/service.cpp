#include "moe.h"
#include "ggml-backend.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <atomic>
#include <chrono>
#include <thread>
static ggml_dsv4f_cpu_fn original_cpu;
static std::atomic<int> delayed{0};
static bool cached = true;
static std::atomic<uint64_t> routing_observations{0};
static bool routing_test=false;
static bool pressure_test = false;
static bool tail_test = false;
static void delayed_cpu(const ggml_tensor * g,const ggml_tensor * u,const ggml_tensor * d,const float * x,const int32_t * ids,const float * w,int nk,uint64_t hits,float limit,float * out) {
    if(delayed.fetch_sub(1)>0)std::this_thread::sleep_for(std::chrono::milliseconds(2));
    original_cpu(g,u,d,x,ids,w,nk,hits,limit,out);
}
static bool check(ggml_backend_t gpu,ggml_backend_t cpu,ggml_type type,ggml_type dtype,int nt=1) {
    constexpr int ne=256,nf=512,experts=8,nk=3;
    routing_observations=0;uint64_t expected_observations=0;
    const bool mapped=std::getenv("DSV4F_TEST_ROUTE_PUBLISH")!=nullptr;
    const bool cpu_only=std::getenv("DSV4F_TEST_ROUTE_CPU")!=nullptr;
    const bool tail_direct=std::getenv("DSV4F_TEST_TAIL_DIRECT")!=nullptr;
    const bool draft=std::getenv("DSV4F_TEST_TAIL_MTP")!=nullptr;
    const int tail_rank=std::getenv("DSV4F_TAIL_SKIP")?std::atoi(std::getenv("DSV4F_TAIL_SKIP")):5;
    const int tail_max=std::getenv("DSV4F_TAIL_SKIP_MAX_TOKENS")?std::atoi(std::getenv("DSV4F_TAIL_SKIP_MAX_TOKENS")):16;
    uint64_t omitted=0,tail_hits=0;
    auto * weights=ggml_init({2*1024*1024,nullptr,true});
    auto * g=ggml_new_tensor_3d(weights,type,ne,nf,experts),*u=ggml_new_tensor_3d(weights,type,ne,nf,experts),*d=ggml_new_tensor_3d(weights,dtype,nf,ne,experts);
    if(draft)ggml_set_name(g,"mtp.1.ffn_gate_exps.weight");
    auto * wb=ggml_backend_alloc_ctx_tensors(weights,cpu);ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::mt19937 rng(42);std::normal_distribution<float> normal(0,.08);
    for(auto * w:{g,u,d}) {std::vector<float> f(ggml_nelements(w));for(auto & v:f)v=normal(rng);ggml_quantize_chunk(w->type,f.data(),w->data,0,w->ne[1]*w->ne[2],w->ne[0],nullptr);}
    ggml_context * ctx[2];ggml_tensor * x[2],*ids[2],*prob[2],*out[2];ggml_cgraph * graph[2];ggml_backend_buffer_t buffer[2]={nullptr,nullptr};
    ggml_tensor * global_storage=nullptr,*map_storage=nullptr,*mapping=nullptr,*prepared=nullptr;
    ggml_backend_t backends[]={gpu,cpu};auto * scheduler=ggml_backend_sched_new(backends,nullptr,2,4096,false,true);
    for(int k=0;k<2;++k) {
        ctx[k]=ggml_init({4*1024*1024,nullptr,true});x[k]=ggml_new_tensor_2d(ctx[k],GGML_TYPE_F32,ne,nt);ids[k]=ggml_new_tensor_2d(ctx[k],GGML_TYPE_I32,nk,nt);prob[k]=ggml_new_tensor_3d(ctx[k],GGML_TYPE_F32,1,nk,nt);
        if(k){
            if(mapped) {
                // Simulate TOP_K's retained token stride and a strided map.
                global_storage=ggml_new_tensor_2d(ctx[k],GGML_TYPE_I32,experts,nt);
                ids[k]=ggml_view_2d(ctx[k],global_storage,nk,nt,experts*4,0);
                map_storage=ggml_new_tensor_2d(ctx[k],GGML_TYPE_I32,2,2*experts);
                mapping=ggml_view_2d(ctx[k],map_storage,1,2*experts,8,0);
            }
            auto * routed=dsv4f_moe(ctx[k],x[k],ids[k],prob[k],g,u,d,.3f);
            if(mapped || (tail_test && !tail_direct))prepared=dsv4f_moe_prepare(ctx[k],routed,mapping);
            out[k]=dsv4f_moe_join(ctx[k],routed,ggml_scale(ctx[k],x[k],.001f));
        }
        else{auto * x3=ggml_reshape_3d(ctx[k],x[k],ne,1,nt);auto * h=ggml_swiglu_clamp(ctx[k],ggml_mul_mat_id(ctx[k],g,x3,ids[k]),ggml_mul_mat_id(ctx[k],u,x3,ids[k]),.3f);auto * weighted=ggml_mul(ctx[k],ggml_mul_mat_id(ctx[k],d,h,ids[k]),prob[k]);auto * sum=ggml_view_2d(ctx[k],weighted,ne,nt,weighted->nb[2],0);for(int j=1;j<nk;++j)sum=ggml_add(ctx[k],sum,ggml_view_2d(ctx[k],weighted,ne,nt,weighted->nb[2],j*weighted->nb[1]));out[k]=ggml_add(ctx[k],sum,ggml_scale(ctx[k],x[k],.001f));}
        graph[k]=ggml_new_graph(ctx[k]);ggml_build_forward_expand(graph[k],out[k]);if(!k)buffer[k]=ggml_backend_alloc_ctx_tensors(ctx[k],cpu);
        else {ggml_set_input(x[k]);if(!mapped)ggml_set_input(ids[k]);ggml_set_input(prob[k]);
            if(mapped){ggml_set_input(global_storage);ggml_set_input(map_storage);}
            if(!ggml_backend_sched_alloc_graph(scheduler,graph[k]))std::abort();
            if(ggml_backend_sched_get_tensor_backend(scheduler,out[k])!=(cpu_only?cpu:gpu) || out[k]->src[0]->src[3]!=g)std::abort();
        }
    }
    original_cpu=ggml_dsv4f_cpu_experts;delayed=8;ggml_dsv4f_cpu_experts=delayed_cpu;
    bool ok=true;double worst=0;
    const bool resize_test=!cpu_only && cached && type==GGML_TYPE_MXFP4 && dtype==GGML_TYPE_MXFP4;
    uint64_t full_routes=0,full_hits=0,unused=0;
    uint64_t pressure_routes=0,pressure_hits=0;
    for(int iteration=0;iteration<96;++iteration){
        // Exercise a sleeping service, in addition to delayed CPU completion,
        // ring reuse, captures, cache phase changes and source invalidation.
        if(iteration==8 || iteration==40)std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if(pressure_test && iteration==84) {
            ggml_backend_sched_synchronize(scheduler);
            const char * previous=std::getenv("DSV4F_VRAM_HEADROOM_MIB");
            const bool had_previous=previous!=nullptr;
            const std::string saved=previous?previous:"";
            size_t free,total;ggml_backend_dev_memory(ggml_backend_get_device(gpu),&free,&total);
            // Deliberately impossible headroom forces the allocator to return
            // every cache block, including the initial region, then reject the
            // allocation. Exercise replay of the existing graph afterwards.
            const std::string impossible=std::to_string((total>>20)+1024);
            setenv("DSV4F_VRAM_HEADROOM_MIB",impossible.c_str(),1);
            auto * rejected=ggml_backend_alloc_buffer(gpu,1<<20);
            ok &= rejected==nullptr;
            if(rejected)ggml_backend_buffer_free(rejected);
            if(had_previous)setenv("DSV4F_VRAM_HEADROOM_MIB",saved.c_str(),1);
            else unsetenv("DSV4F_VRAM_HEADROOM_MIB");
            ggml_dsv4f_experts.gpu_statistics(&pressure_routes,&pressure_hits,&unused);
        }
        if(pressure_test && iteration==90) {
            ggml_backend_sched_synchronize(scheduler);
            uint64_t r,h;ggml_dsv4f_experts.gpu_statistics(&r,&h,&unused);
            ok &= r-pressure_routes==uint64_t(6*nk*nt) && h==pressure_hits;
            // Regrow from zero without discarding the captured graph. The
            // pointer table and lookup must make its new cache entries usable.
            if(resize_test) {
                setenv("DSV4F_EXPERT_CACHE_MIB","16",1);
                ok &= ggml_dsv4f_experts.gpu_resize(true);
            }
        }
        if(resize_test && iteration==24) {
            ggml_backend_sched_synchronize(scheduler);
            ggml_dsv4f_experts.gpu_trim_workspace(gpu);
            // More than 64 small experts exercises multiple cache blocks.
            setenv("DSV4F_EXPERT_CACHE_MIB","16",1);
            ok &= ggml_dsv4f_experts.gpu_resize(true);
        }
        if(resize_test && iteration==48) {
            ok &= ggml_dsv4f_experts.gpu_resize(true); // drain counters, retain allocation
            ggml_dsv4f_experts.gpu_statistics(&full_routes,&full_hits,&unused);
        }
        if(resize_test && iteration==64) {
            ok &= ggml_dsv4f_experts.gpu_resize(true);
            uint64_t r,h;ggml_dsv4f_experts.gpu_statistics(&r,&h,&unused);
            // The base fits five experts; all eight can hit only if the new
            // extension is read by GPU kernels, including graph replays.
            ok &= r-full_routes==uint64_t(16*nk*nt) && h-full_hits==r-full_routes;
            full_routes=r;full_hits=h;
            ggml_backend_sched_synchronize(scheduler);
            ggml_dsv4f_experts.gpu_trim_workspace(gpu);
            ok &= ggml_dsv4f_experts.gpu_resize(false);
            setenv("DSV4F_EXPERT_CACHE_MIB","1",1);
        }
        if(resize_test && iteration==80) {
            ok &= ggml_dsv4f_experts.gpu_resize(false);
            uint64_t r,h;ggml_dsv4f_experts.gpu_statistics(&r,&h,&unused);
            // The shifted hot set includes three experts that first entered
            // through the extension. They must survive its removal via D2D.
            ok &= r-full_routes==uint64_t(16*nk*nt) && h-full_hits==r-full_routes;
        }
        std::vector<float> input(ne*nt),a(ne*nt),b(ne*nt);for(auto & v:input)v=normal(rng)*8;std::vector<int> selected(nk*nt);std::vector<float> w(nk*nt);for(int t=0;t<nt;++t)for(int j=0;j<nk;++j){
            selected[t*nk+j]=resize_test && iteration<80?(iteration+t*3+j)%5+(iteration<24?0:3):(iteration+t*3+j*2)%experts;
            w[t*nk+j]=float(j+1)/6;}
        if(tail_test && nt>1) {
            // The tail expert of token zero is high-ranked in a later token;
            // it must be kept even though token zero publishes first.
            selected[nk]=selected[1];
        }
        // Leave only tail routes after real CPU answers, including ring reuse.
        // With no cache these requests must join a fresh zero CPU contribution.
        if(tail_test && (iteration==14 || iteration==46))
            for(int t=0;t<nt;++t)w[t*nk]=0;
        // A miss followed by an empty format must not reuse its old CPU answer.
        // Multi-token replays also mix a skipped token with real CPU work.
        const auto global_w=w;
        if(std::getenv("DSV4F_SKIP_NO_MISS") && std::atoi(std::getenv("DSV4F_SKIP_NO_MISS")) &&
           (iteration==12 || iteration==13 || iteration==36))
            for(int t=0;t<nt;++t)if(iteration!=13 || t%2==0)std::fill_n(w.data()+t*nk,nk,0.f);
        std::vector<int32_t> globals(experts*nt,0),map(4*experts,-777);
        if(mapped) {
            for(int i=0;i<2*experts;++i)map[2*i]=i<experts?(i^5):-1;
            for(int t=0;t<nt;++t)for(int j=0;j<nk;++j) {
                const bool absent=(iteration==12 || iteration==36 || (iteration==13 && t%2==0));
                globals[t*experts+j]=absent?experts+j:(selected[t*nk+j]^5);
                if(absent){selected[t*nk+j]=0;w[t*nk+j]=0.f;}
            }
            ggml_backend_tensor_set(global_storage,globals.data(),0,globals.size()*4);
            ggml_backend_tensor_set(map_storage,map.data(),0,map.size()*4);
        }
        for(float weight:w)expected_observations+=weight!=0;
        auto reference_w=w;
        for(int pass=0;pass<2;++pass) {
            const int k=tail_test?1-pass:pass;
            ggml_backend_tensor_set(x[k],input.data(),0,ne*nt*sizeof(float));
            if(!k || !mapped)ggml_backend_tensor_set(ids[k],selected.data(),0,selected.size()*sizeof(int));
            const auto & pw=k?(mapped?global_w:w):reference_w;
            ggml_backend_tensor_set(prob[k],pw.data(),0,pw.size()*sizeof(float));
            if((k?ggml_backend_sched_graph_compute(scheduler,graph[k]):ggml_backend_graph_compute(cpu,graph[k]))!=GGML_STATUS_SUCCESS)ok=false;
            if(k && tail_test) {
                // Independent oracle: compare against a full CPU MoE with
                // only eligible cache-missing weights set to zero. Read the
                // actual routing plan so cache races cannot bias the oracle.
                std::vector<int32_t> plans((mapped?4:2)*nk*nt,-1);
                if(prepared)ggml_backend_tensor_get(prepared,plans.data(),0,plans.size()*4);
                for(int t=0;t<nt;++t)for(int j=0;j<nk;++j) {
                    const int index=t*nk+j;
                    const int slot=prepared?plans[t*(mapped?4:2)*nk+(mapped?2*nk:0)+j]:-1;
                    bool high=false;
                    for(int q=0;q<nt;++q)for(int a=0;a<std::min(nk,tail_rank);++a)
                        high|=w[q*nk+a]!=0 && selected[q*nk+a]==selected[index];
                    const bool eligible=!draft && nt<=tail_max && tail_rank>0 && j>=tail_rank && !high && w[index]!=0;
                    tail_hits+=eligible && slot>=0;
                    if(eligible && slot<0){reference_w[index]=0;++omitted;}
                }
            }
        }
        if(mapped) {
            std::vector<int32_t> words(4*nk*nt);ggml_backend_tensor_get(prepared,words.data(),0,words.size()*4);
            for(int t=0;t<nt;++t)for(int j=0;j<nk;++j) {
                float weight;std::memcpy(&weight,&words[t*4*nk+nk+j],4);
                ok &= words[t*4*nk+j]==selected[t*nk+j] && weight==w[t*nk+j];
            }
        }
        ggml_backend_tensor_get(out[0],a.data(),0,ne*nt*sizeof(float));ggml_backend_tensor_get(out[1],b.data(),0,ne*nt*sizeof(float));double error=0,norm=0;for(int i=0;i<ne*nt;++i){error+=(a[i]-b[i])*(a[i]-b[i]);norm+=a[i]*a[i];ok&=std::isfinite(b[i]);}double rel=std::sqrt(error/std::max(norm,1e-20));worst=std::max(worst,rel);ok&=rel<.04;
        if(pressure_test && resize_test && iteration>=90) {
            // Regrowth admits weights asynchronously. Tiny synthetic requests
            // can all finish before the loader is scheduled. Drain admission
            // between these six replays before asserting a restored cache hit;
            // keep the existing graph and cache capacity throughout.
            ok &= ggml_dsv4f_experts.gpu_resize(true);
        }
    }
    if(tail_test) {
        if(!draft && nt<=tail_max && tail_rank>0 && tail_rank<nk)ok &= omitted>0;
        else ok &= omitted==0;
        std::printf("Tail skip oracle: nt=%d rank=%d omitted=%llu cached_tail=%llu draft=%d direct=%d\n",nt,tail_rank,(unsigned long long)omitted,(unsigned long long)tail_hits,int(draft),int(tail_direct));
    }
    if(routing_test) {
        ggml_dsv4f_experts.gpu_drain();
        const auto observed=routing_observations.load();
        if(observed!=expected_observations)std::fprintf(stderr,"routing counters: observed=%llu expected=%llu\n",(unsigned long long)observed,(unsigned long long)expected_observations);
        ok &= observed==expected_observations;
    }
    uint64_t routes=0,hits=0,admissions=0;ggml_dsv4f_experts.gpu_statistics(&routes,&hits,&admissions);
    if(pressure_test && resize_test) {
        if(hits<=pressure_hits)std::fprintf(stderr,"headroom regrow checkpoint: hits=%llu before=%llu admissions=%llu\n",(unsigned long long)hits,(unsigned long long)pressure_hits,(unsigned long long)admissions);
        ok &= hits>pressure_hits;
    }
    const char * policy=std::getenv("DSV4F_CACHE_POLICY");
    const bool conservative=policy && !std::strcmp(policy,"aged");
    // Uniform Q4_K/Q6_K routes need not churn all eight experts with a conservative
    // admission threshold. Require cache population here; the policy test and
    // MXFP4 hot-set shift independently check adaptation and replacement.
    if(!cpu_only)ok &= routes>0 && (cached ? hits>0 && hits<routes && admissions>=(conservative?4:6) : hits==0 && admissions==0);
    printf("Device service + deferred shared join nt=%d %s/%s worst relative RMSE=%g routes=%llu hits=%llu admissions=%llu %s\n",nt,ggml_type_name(type),ggml_type_name(dtype),worst,(unsigned long long)routes,(unsigned long long)hits,(unsigned long long)admissions,ok?"PASS":"FAIL");
    // Both the service and loader must retire before the source RAM is freed.
    ggml_dsv4f_experts.invalidate(g->data,ggml_nbytes(g));ggml_dsv4f_cpu_experts=original_cpu;
    ggml_backend_sched_free(scheduler);
    for(int k=0;k<2;++k){if(buffer[k])ggml_backend_buffer_free(buffer[k]);ggml_free(ctx[k]);}ggml_backend_buffer_free(wb);ggml_free(weights);return ok;
}
int main(int argc,char ** argv) {
    cached = argc < 3;
    pressure_test = argc > 2 && !std::strcmp(argv[2],"pressure");
    if(pressure_test)cached=true;
    setenv("DSV4F_GPU_SERVICE","1",1);setenv("DSV4F_GPU_WAIT",argc>1?argv[1]:"poll",1);setenv("DSV4F_EXPERT_CACHE_MIB",cached?"1":"0",1);setenv("GGML_CUDA_MOE_CACHE","0",1);
    if(std::getenv("DSV4F_TEST_ROUTE_CPU"))setenv("DSV4F_GPU_SERVICE","0",1);
    tail_test=std::getenv("DSV4F_TEST_TAIL_SKIP")!=nullptr;
    routing_test=std::getenv("DSV4F_TEST_ADAPTIVE_ROUTING")!=nullptr;
    if(routing_test)ggml_dsv4f_routing={
        [](const ggml_tensor * g)->void *{return g->data;},
        [](void *,const int32_t *,const float * w,int n){for(int i=0;i<n;++i)if(w[i]!=0)++routing_observations;},
        [](const void *,int)->intptr_t{return 0;}};
    ggml_backend_load_all();ggml_cpu_init();auto * gpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU,nullptr);auto * cpu=ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU,nullptr);
    if(!gpu||!cpu)return tail_test?77:2;
    bool ok=check(gpu,cpu,GGML_TYPE_MXFP4,GGML_TYPE_MXFP4);ok&=check(gpu,cpu,GGML_TYPE_Q4_K,GGML_TYPE_Q6_K);for(int nt:{2,4}){ok&=check(gpu,cpu,GGML_TYPE_MXFP4,GGML_TYPE_MXFP4,nt);ok&=check(gpu,cpu,GGML_TYPE_Q4_K,GGML_TYPE_Q6_K,nt);}
    ggml_backend_free(gpu);ggml_backend_free(cpu);return ok?0:1;
}
