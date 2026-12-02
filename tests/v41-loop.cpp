#include "models/deepseek41.h"
#include "dsv41-loop.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "nlohmann/json.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>

using json=nlohmann::json;
int main(int argc,char ** argv) {
    if(argc<3)return 2;
    ggml_backend_load_all();
    const bool gpu=argc>3;
    auto * dev=ggml_backend_dev_by_type(gpu?GGML_BACKEND_DEVICE_TYPE_GPU:GGML_BACKEND_DEVICE_TYPE_CPU);
    if(!dev)return 77;
    setenv("DSV4F_LOOP_DIR",argv[2],1);setenv("DSV4F_LOOP_CD_OMEGA","0.3",1);
    auto params=llama_model_default_params();params.n_gpu_layers=gpu?99:0;
    params.use_extra_bufts=false;params.load_mode=LLAMA_LOAD_MODE_NONE;
    auto * model=llama_model_load_from_file(argv[1],params);if(!model)return 1;
    auto & m=dynamic_cast<llama_model_deepseek41 &>(*model);
    std::ifstream file(std::string(argv[2])+"/oracle.json");const auto oracle=json::parse(file);
    ggml_backend_ptr backend(ggml_backend_dev_init(dev,nullptr));
    bool ok=true;
    auto check=[&](const std::string & name,const json & expected,auto build) {
        ggml_context_ptr ctx(ggml_init({4*1024*1024,nullptr,true}));
        std::vector<std::pair<ggml_tensor *,std::vector<float>>> inputs;
        auto input=[&](const json & values,int d,int h,int n) {
            auto * t=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,d,h,n);ggml_set_input(t);
            inputs.emplace_back(t,values.template get<std::vector<float>>());return t;
        };
        auto * output=build(ctx.get(),input);ggml_set_output(output);
        auto * graph=ggml_new_graph_custom(ctx.get(),1024,false);ggml_build_forward_expand(graph,output);
        ggml_gallocr_ptr alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if(!ggml_gallocr_alloc_graph(alloc.get(),graph))throw std::runtime_error("allocation");
        for(auto & v:inputs)ggml_backend_tensor_set(v.first,v.second.data(),0,ggml_nbytes(v.first));
        if(ggml_backend_graph_compute(backend.get(),graph)!=GGML_STATUS_SUCCESS)throw std::runtime_error("compute");
        std::vector<float> got(ggml_nelements(output));ggml_backend_tensor_get(output,got.data(),0,ggml_nbytes(output));
        const auto want=expected.get<std::vector<float>>();
        if(got.size()!=want.size())throw std::runtime_error("shape");
        float error=0;
        for(size_t i=0;i<got.size();++i) {
            error=std::max(error,std::abs(got[i]-want[i]));
            ok &= std::isfinite(got[i]) && std::abs(got[i]-want[i])<5e-5f;
        }
        std::cout<<name<<" max_abs_error="<<error<<'\n';
    };
    check("workspace-entry",oracle.at("entry"),[&](ggml_context * ctx,auto input) {
        return m.loop->entry(ctx,2,input(oracle.at("anchor"),m.hparams.n_embd,4,3),input(oracle.at("state"),m.hparams.n_embd,4,3));
    });
    check("loopcd",oracle.at("contrast"),[&](ggml_context * ctx,auto input) {
        return m.loop->contrast(ctx,input(oracle.at("state"),m.hparams.n_embd,4,3),input(oracle.at("anchor"),m.hparams.n_embd,4,3));
    });
    for(const auto & v:oracle.at("projections")) {
        const std::string key=v.at("key");const auto dot=key.find('.',7);
        const int layer=std::stoi(key.substr(7,dot-7));
        check(key,v.at("out"),[&](ggml_context * ctx,auto input) {
            return m.loop->project(ctx,layer,key.substr(dot+1),input(v.at("in"),v.at("ni"),3,1),input(v.at("base"),v.at("no"),3,1));
        });
    }
    llama_model_free(model);
    return ok?0:1;
}
