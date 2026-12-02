#pragma once
#include "ggml.h"
#include <map>
#include <string>
#include <vector>

struct llama_model_deepseek41;

// Native sushi-dsv41-loop-v1 weights. All adapter arithmetic uses FP32,
// matching the existing engine's FP32 residual/projection representation.
struct dsv41_loop {
    int begin=0, end=0, passes=1, trained_passes=1, rank=0;
    float scale=0, omega=0;
    bool control=false;
    std::string signature;
    std::map<std::string, ggml_tensor *> tensors;
    std::vector<int> coda;

    explicit dsv41_loop(llama_model_deepseek41 & model, const std::string & path);
    bool core(int layer) const { return layer>=begin && layer<end; }
    int cache_index(int layer, int pass, int layers) const {
        return core(layer) && pass ? layers+(pass-1)*(end-begin)+layer-begin : layer;
    }
    int cache_layers(int layers) const { return layers+(passes-1)*(end-begin); }
    int physical_layer(int index, int layers) const { return index<layers?index:begin+(index-layers)%(end-begin); }
    bool adapted(int layer, int pass) const;
    ggml_tensor * project(ggml_context * ctx, int layer, const std::string & role,
                          ggml_tensor * input, ggml_tensor * base) const;
    ggml_tensor * entry(ggml_context * ctx, int pass, ggml_tensor * anchor, ggml_tensor * state) const;
    ggml_tensor * contrast(ggml_context * ctx, ggml_tensor * state, ggml_tensor * reference) const;
};
