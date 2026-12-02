#include "dsv41-loop.h"
#include "models/deepseek41.h"
#include "ggml-backend.h"
#include "hash/hash.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

using json = nlohmann::json;
namespace {
[[noreturn]] void fail(const std::string & what) { throw std::runtime_error("[dsv4f-loop] "+what); }
json read_json(const std::string & path) {
    std::ifstream f(path); if(!f)fail("cannot read "+path);
    return json::parse(f);
}
struct safetensors {
    std::vector<char> bytes;
    json header;
    size_t start;
    safetensors(const std::string & path, const std::string & expected) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f || f.tellg()<8)fail("cannot read safetensors: "+path);
        const auto size=static_cast<size_t>(f.tellg());
        if(size>512u*1024*1024)fail("adapter file exceeds 512 MiB: "+path);
        bytes.resize(size);f.seekg(0);f.read(bytes.data(),bytes.size());
        if(!f)fail("truncated adapter: "+path);
        if(expected.size()!=64 || hash_sha256_hex(bytes.data(),bytes.size())!=expected)fail("SHA256 mismatch: "+path);
        uint64_t n=0;std::memcpy(&n,bytes.data(),8);
        if(n>size-8 || n>16*1024*1024)fail("invalid safetensors header: "+path);
        start=8+n;header=json::parse(bytes.data()+8,bytes.data()+start);
    }
    std::vector<float> get(const std::string & key, int rows, int cols, bool transpose) const {
        if(!header.contains(key))fail("missing tensor "+key);
        const auto & h=header.at(key);
        if(h.at("dtype")!="F32" || h.at("shape")!=json::array({rows,cols}))fail("incompatible tensor "+key);
        const auto offsets=h.at("data_offsets").get<std::vector<uint64_t>>();
        const size_t size=size_t(rows)*cols*sizeof(float);
        if(offsets.size()!=2 || offsets[0]>offsets[1] || offsets[1]>bytes.size()-start || offsets[1]-offsets[0]!=size)fail("invalid offsets for "+key);
        std::vector<float> data(size/sizeof(float)), out(data.size());
        std::memcpy(data.data(),bytes.data()+start+offsets[0],size);
        for(float v:data)if(!std::isfinite(v))fail("non-finite tensor "+key);
        if(!transpose)return data;
        for(int r=0;r<rows;++r)for(int c=0;c<cols;++c)out[size_t(c)*rows+r]=data[size_t(r)*cols+c];
        return out;
    }
};
ggml_tensor * mm(ggml_context * c,ggml_tensor * w,ggml_tensor * x) {
    auto * y=ggml_mul_mat(c,w,x);ggml_prec_set_acc(y,GGML_PREC_F32);return y;
}
ggml_tensor * rms(ggml_context * c,ggml_tensor * x) {
    return ggml_sqrt(c,ggml_scale_bias(c,ggml_mean(c,ggml_sqr(c,x)),1.f,1e-6f));
}
}

dsv41_loop::dsv41_loop(llama_model_deepseek41 & m,const std::string & path) {
    const auto meta=read_json(path+"/loop.json");
    if(meta.at("format")!="sushi-dsv41-loop-v1")fail("unsupported loop format");
    const auto core=meta.at("core").get<std::vector<int>>();
    if(core.size()!=2)fail("core must be a half-open layer range");
    begin=core[0];end=core[1];trained_passes=meta.at("passes");passes=trained_passes;
    rank=meta.at("lora_rank");scale=meta.at("lora_scale");control=meta.value("control",false);
    coda=meta.at("coda").get<std::vector<int>>();
    if(const char * v=std::getenv("DSV4F_LOOP_PASSES")) {
        if(std::strlen(v)!=1 || *v<'1' || *v>'4')fail("DSV4F_LOOP_PASSES must be 1..4");
        passes=*v-'0';
    }
    if(const char * v=std::getenv("DSV4F_LOOP_CD_OMEGA")) {
        char * tail=nullptr;omega=std::strtof(v,&tail);
        if(tail==v || *tail || !std::isfinite(omega) || omega<0 || omega>1)fail("DSV4F_LOOP_CD_OMEGA must be finite in 0..1");
    }
    if(begin<0 || end<=begin || end>int(m.hparams.n_layer()) || trained_passes<2 || trained_passes>4 ||
       rank<1 || rank>1024 || !std::isfinite(scale) || scale<=0 ||
       meta.at("hidden")!=m.hparams.n_embd || meta.at("hc_mult")!=m.hc || meta.value("lora_round","")!="trainer")fail("incompatible model/loop geometry or rounding mode");
    for(int l:coda)if(l<end || l>=int(m.hparams.n_layer()))fail("invalid coda layer");
    if(std::set<int>(coda.begin(),coda.end()).size()!=coda.size())fail("duplicate coda layers");
    const int er=meta.at("entry_rank");if(er<1 || er>4096)fail("invalid entry rank");
    // Include configuration and verified payload identities in session compatibility.
    const auto identity=meta.dump()+":"+std::to_string(passes)+":"+json(omega).dump();
    signature=hash_sha256_hex(identity.data(),identity.size());
    auto load=[&](const safetensors & file,const std::string & key,int rows,int cols,bool transpose,
                  ggml_context * ctx,std::vector<std::pair<ggml_tensor *,std::vector<float>>> & values) {
        auto data=file.get(key,rows,cols,transpose);
        auto * t=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,transpose?rows:cols,transpose?cols:rows);
        ggml_set_name(t,key.c_str());tensors.emplace(key,t);values.emplace_back(t,std::move(data));
    };
    auto upload=[&](ggml_context_ptr ctx,int layer,std::vector<std::pair<ggml_tensor *,std::vector<float>>> & values) {
        auto buft=ggml_backend_dev_buffer_type(m.dev_layer(layer));
        ggml_backend_buffer_ptr buffer(m.hparams.no_alloc?ggml_backend_buft_alloc_buffer(buft,0):ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),buft));
        if(!buffer)fail("adapter allocation failed");
        for(auto & v:values) {
            if(m.hparams.no_alloc)v.first->buffer=buffer.get();
            else ggml_backend_tensor_set(v.first,v.second.data(),0,ggml_nbytes(v.first));
        }
        m.add_constant_buffer(std::move(ctx),std::move(buffer));
    };
    safetensors entries(path+"/entry.safetensors",meta.at("entry_sha256"));
    for(int p=1;p<trained_passes;++p) {
        ggml_context_ptr ctx(ggml_init({8*ggml_tensor_overhead(),nullptr,true}));
        std::vector<std::pair<ggml_tensor *,std::vector<float>>> values;
        const auto key="entry.p"+std::to_string(p)+".";
        load(entries,key+"gs",m.hc,m.hparams.n_embd,false,ctx.get(),values);
        load(entries,key+"gm",m.hc,m.hparams.n_embd,false,ctx.get(),values);
        load(entries,key+"a",2*m.hparams.n_embd,er,true,ctx.get(),values);
        load(entries,key+"b",er,m.hparams.n_embd,true,ctx.get(),values);
        upload(std::move(ctx),begin,values);
    }
    for(const std::string role:{"core","coda"}) {
        const auto cfg=read_json(path+"/"+role+"/adapter_config.json");
        auto layers=cfg.at("adapter_layers").get<std::vector<int>>();
        std::vector<int> expected=coda;if(role=="core"){expected.clear();for(int l=begin;l<end;++l)expected.push_back(l);}
        const auto hash=meta.at("adapters").at(role).at("adapter_sha256").get<std::string>();
        const std::set<std::string> targets={"shexp_w1","shexp_w2","shexp_w3","wkv","wo_a","wo_b","wq_a","wq_b"};
        if(cfg.at("format")!="exl3-mlx-deepseek-short-text-v1-wide1" || layers!=expected ||
           cfg.at("rank")!=rank || cfg.at("alpha").get<float>()/rank!=scale || cfg.at("wo_a_groups")!=m.og ||
           cfg.at("targets").get<std::set<std::string>>()!=targets || !cfg.at("expert_adapter_layers").empty() ||
           cfg.at("adapter_sha256")!=hash || meta.at("adapters").at(role).at("layers")!=json(expected) ||
           meta.at("adapters").at(role).at("targets").get<std::set<std::string>>()!=targets)fail("incompatible "+role+" adapter config");
        safetensors file(path+"/"+role+"/adapter.safetensors",hash);
        for(int l:layers) {
            ggml_context_ptr ctx(ggml_init({(2*(m.og+7)+4)*ggml_tensor_overhead(),nullptr,true}));
            std::vector<std::pair<ggml_tensor *,std::vector<float>>> values;
            auto pair=[&](const std::string & name,int in,int out) {
                const auto key="blocks."+std::to_string(l)+"."+name;
                load(file,key+".lora_a",in,rank,true,ctx.get(),values);
                load(file,key+".lora_b",rank,out,true,ctx.get(),values);
            };
            pair("attn.linears.wq_a",m.hparams.n_embd,m.hparams.n_lora_q);
            pair("attn.linears.wq_b",m.hparams.n_lora_q,m.hparams.n_head()*m.hparams.n_embd_head_k());
            pair("attn.linears.wkv",m.hparams.n_embd,m.hparams.n_embd_head_k());
            for(int g=0;g<m.og;++g)pair("attn.linears.wo_a.g"+std::to_string(g),m.hparams.n_head()*m.hparams.n_embd_head_k()/m.og,m.ol);
            pair("attn.linears.wo_b",m.og*m.ol,m.hparams.n_embd);
            pair("ffn.shared_experts.w1",m.hparams.n_embd,m.ff);
            pair("ffn.shared_experts.w3",m.hparams.n_embd,m.ff);
            pair("ffn.shared_experts.w2",m.ff,m.hparams.n_embd);
            upload(std::move(ctx),l,values);
        }
        if(file.header.size()-file.header.count("__metadata__")!=size_t(layers.size()*2*(m.og+7)))fail("unexpected "+role+" adapter tensor inventory");
    }
    std::fprintf(stderr,"[dsv4f-loop] core=[%d,%d) passes=%d trained=%d coda=%zu omega=%g tensors=%zu FP32\n",begin,end,passes,trained_passes,coda.size(),omega,tensors.size());
}
bool dsv41_loop::adapted(int layer,int pass) const {
    return core(layer)?pass>0 || control:(passes>1 || control) && std::find(coda.begin(),coda.end(),layer)!=coda.end();
}
ggml_tensor * dsv41_loop::project(ggml_context * ctx,int layer,const std::string & role,ggml_tensor * input,ggml_tensor * base) const {
    const auto key="blocks."+std::to_string(layer)+"."+role;
    auto * delta=mm(ctx,tensors.at(key+".lora_b"),mm(ctx,tensors.at(key+".lora_a"),input));
    return ggml_add(ctx,base,ggml_scale(ctx,delta,scale));
}
ggml_tensor * dsv41_loop::entry(ggml_context * ctx,int pass,ggml_tensor * anchor,ggml_tensor * state) const {
    const auto key="entry.p"+std::to_string(std::min(pass,trained_passes-1))+".";
    auto * ns=ggml_rms_norm(ctx,state,1e-6f);auto * na=ggml_rms_norm(ctx,anchor,1e-6f);
    auto * matched=ggml_mul(ctx,ns,ggml_div(ctx,rms(ctx,anchor),rms(ctx,ns)));
    // ggml matmul treats HC as a batch dimension. Fold HC/token together for
    // this shared per-stream projection, then restore [D,HC,N].
    auto * pair=ggml_cont_2d(ctx,ggml_concat(ctx,ns,na,0),2*anchor->ne[0],anchor->ne[1]*anchor->ne[2]);
    auto * delta=mm(ctx,tensors.at(key+"b"),mm(ctx,tensors.at(key+"a"),pair));
    delta=ggml_reshape_3d(ctx,delta,anchor->ne[0],anchor->ne[1],anchor->ne[2]);
    auto * out=ggml_add(ctx,anchor,ggml_mul(ctx,ggml_sub(ctx,matched,anchor),ggml_tanh(ctx,tensors.at(key+"gs"))));
    return ggml_add(ctx,out,ggml_mul(ctx,delta,tensors.at(key+"gm")));
}
ggml_tensor * dsv41_loop::contrast(ggml_context * ctx,ggml_tensor * state,ggml_tensor * reference) const {
    if(!omega || passes<2)return state;
    auto * pushed=ggml_add(ctx,state,ggml_scale(ctx,ggml_sub(ctx,state,reference),omega));
    return ggml_mul(ctx,pushed,ggml_div(ctx,rms(ctx,state),rms(ctx,pushed)));
}
