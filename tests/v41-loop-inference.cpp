#include "models/deepseek41.h"
#include "llama-kv-cache-dsv41.h"
#include "dsv41-loop.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool ok,const char * message) { if(!ok)throw std::runtime_error(message); }
static std::vector<float> decode(llama_context * ctx,int start,int count) {
    auto b=llama_batch_init(count,0,1);b.n_tokens=count;
    for(int i=0;i<count;++i) {
        b.token[i]=2+(start+i)%30;b.pos[i]=start+i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=1;
    }
    const int status=llama_decode(ctx,b);llama_batch_free(b);require(!status,"decode failed");
    const int nv=llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    std::vector<float> result;
    for(int i=0;i<count;++i) {
        const auto * logits=llama_get_logits_ith(ctx,i);result.insert(result.end(),logits,logits+nv);
    }
    for(float x:result)require(std::isfinite(x),"non-finite logits");
    return result;
}
static void equal(const std::vector<float> & a,const std::vector<float> & b,const char * site,float tolerance=1e-4f) {
    require(a.size()==b.size(),"output size changed");
    for(size_t i=0;i<a.size();++i)if(std::abs(a[i]-b[i])>=tolerance) {
        std::fprintf(stderr,"%s index=%zu expected=%g got=%g diff=%g\n",site,i,a[i],b[i],a[i]-b[i]);
        require(false,"replay/rollback/session logits changed");
    }
}
static std::vector<float> run(llama_model_deepseek41 & m,bool gpu,bool check) {
    auto params=llama_context_default_params();params.n_ctx=1024;params.n_batch=512;params.n_ubatch=32;
    params.n_seq_max=1;params.n_threads=params.n_threads_batch=4;params.type_k=params.type_v=GGML_TYPE_Q8_0;
    params.offload_kqv=gpu;params.op_offload=gpu;params.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx=llama_init_from_model(&m,params);require(ctx,"context allocation");
    auto * cache=dynamic_cast<llama_kv_cache_dsv41 *>(llama_get_memory(ctx));require(cache,"cache type");
    require(cache->layers41.size()==size_t(m.loop?m.loop->cache_layers(m.hparams.n_layer()):m.hparams.n_layer()),"per-pass cache count");
    require(cache->window_capacity<cache->capacity,"test must wrap the KV ring");
    for(int i=0;i<300;i+=gpu?1:25)decode(ctx,i,gpu?1:25);
    decode(ctx,300,1);
    std::vector<uint8_t> state(llama_state_get_size(ctx));
    require(llama_state_get_data(ctx,state.data(),state.size())==state.size(),"state write");
    for(auto & layer:cache->layers41)for(auto pair:{std::make_pair(layer.raw,&layer.raw_history),std::make_pair(layer.state,&layer.state_history),std::make_pair(layer.score,&layer.score_history)}) {
        if(!pair.first || !pair.second->host)continue;
        std::vector<char> row(pair.first->nb[1]);
        for(int pos=293;pos<301;++pos) {
            ggml_backend_tensor_get(pair.first,row.data(),(pos%cache->window_capacity)*row.size(),row.size());
            require(!std::memcmp(row.data(),(const char *)pair.second->host->data+pos*row.size(),row.size()),"rollback history differs from KV ring");
        }
    }
    auto expected=decode(ctx,301,1);
    if(check) {
        require(llama_memory_seq_rm(llama_get_memory(ctx),0,301,-1),"rollback");
        equal(expected,decode(ctx,301,1),"rollback");
        require(llama_state_set_data(ctx,state.data(),state.size())==state.size(),"state read");
        equal(expected,decode(ctx,301,1),"restore");
        llama_memory_clear(llama_get_memory(ctx),true);
        require(llama_state_set_data(ctx,state.data(),state.size())==state.size(),"state read after clear");
        equal(expected,decode(ctx,301,1),"restore after clear");
        if(m.loop) {
            auto corrupt=state;
            auto found=std::search(corrupt.begin(),corrupt.end(),m.loop->signature.begin(),m.loop->signature.end());
            require(found!=corrupt.end(),"session missing loop identity");*found^=1;
            require(llama_state_set_data(ctx,corrupt.data(),corrupt.size())==0,"mismatched loop identity accepted");
        }
        llama_free(ctx);
        // Restore positional history into a different ring/window size.
        params.n_ubatch=257;ctx=llama_init_from_model(&m,params);require(ctx,"second context allocation");
        require(llama_state_set_data(ctx,state.data(),state.size())==state.size(),"cross-window restore");
        // Different window lengths change the FP16 attention reduction layout;
        // use the existing V4.1 cross-window test's 1e-3 absolute tolerance.
        equal(expected,decode(ctx,301,1),"cross-window restore",1e-3f);
    }
    llama_free(ctx);return expected;
}
int main(int argc,char ** argv) {
    if(argc<2)return 2;
    const bool gpu=argc>2;
    ggml_backend_load_all();
    if(gpu && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU))return 77;
    auto params=llama_model_default_params();params.n_gpu_layers=gpu?99:0;params.use_extra_bufts=false;
    params.load_mode=LLAMA_LOAD_MODE_NONE;
    llama_model_tensor_buft_override overrides[]={{"\\.ffn_(gate|up|down)_exps",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    params.tensor_buft_overrides=overrides;
    auto * base=llama_model_load_from_file(argv[1],params);require(base,"model load");
    auto & m=dynamic_cast<llama_model_deepseek41 &>(*base);require(bool(m.loop),"loop adapter missing");
    const int passes=m.loop->passes;
    auto looped=run(m,gpu,true);
    auto loop=std::move(m.loop);auto stock=run(m,gpu,false);m.loop=std::move(loop);
    if(passes==1) {
        if(gpu) {
            // Independently allocated HIP contexts may choose different FP16
            // reductions. Compare the complete logits vector by relative RMSE.
            double error=0,norm=0;
            for(size_t i=0;i<stock.size();++i){error+=std::pow(looped[i]-stock[i],2);norm+=std::pow(stock[i],2);}
            const double relative=std::sqrt(error/std::max(norm,1e-30));
            std::printf("one-pass stock relative_rmse=%g\n",relative);
            require(relative<1e-3,"one-pass GPU stock parity");
        }
        else require(looped==stock,"one-pass logits must be bit-exact stock");
    }
    else require(looped!=stock,"trained recurrent adapter has no effect");
    llama_model_free(base);
    std::printf("loop inference %s depth=%d: ring rollback, session replay, cross-window restore, identity rejection, stock comparison PASS\n",gpu?"GPU":"CPU",passes);
}
