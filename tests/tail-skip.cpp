#include "ggml-dsv4f-tail-skip.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

static void require(bool value) {
    if (!value) { std::fputs("tail skip policy FAIL\n",stderr); std::exit(1); }
}

int main() {
    // V4.1's default rank 5 targets the sixth selected expert.
    const int32_t six_ids[6]={0,1,2,3,4,5};
    const float six_w[6]={.25f,.2f,.18f,.15f,.12f,.1f};
    require(ggml_dsv4f_tail_only(5,5,5,6,1,six_ids,24,six_w,4,24));
    require(!ggml_dsv4f_tail_only(4,4,5,6,1,six_ids,24,six_w,4,24));
    // Avalon's zero-based rank 7 targets the eighth expert. A head
    // occurrence in a LATER token protects every occurrence of that expert.
    int32_t ids[16]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,7};
    float w[16];std::fill_n(w,16,0.125f);
    auto tail=[&](int e,int k,int rank,int nt) {
        return ggml_dsv4f_tail_only(e,k,rank,8,nt,ids,8*4,w,4,8*4);
    };
    require(tail(7,7,7,2));
    require(!tail(6,6,7,2));
    require(!tail(7,7,0,2));
    require(!tail(7,7,8,2));
    ids[8]=7;require(!tail(7,7,7,2));
    // A masked-out format slot aliases expert zero after local-ID clamping.
    ids[7]=0;ids[15]=0;w[0]=0;ids[8]=0;w[8]=0;
    require(tail(0,7,7,2));
    w[8]=.125f;require(!tail(0,7,7,2));

    std::mt19937 rng(57491);
    uint64_t checked=0;
    for(int nk:{1,2,8,16,63})for(int nt:{1,2,4,16,17})for(int trial=0;trial<100;++trial) {
        // Retain TOP_K's token stride and noncontiguous weight dimensions.
        const size_t is=nk+13,ws=3,wts=nk*ws+5;
        std::vector<int32_t> selected(is*nt,-777);
        std::vector<float> weights(wts*nt,-777.f);
        std::map<int,int> best;
        for(int t=0;t<nt;++t)for(int k=0;k<nk;++k) {
            const int e=rng()%32;const float weight=rng()%4?float(1+rng()%100)/100.f:0.f;
            selected[t*is+k]=e;weights[t*wts+k*ws]=weight;
            if(weight!=0) {
                const auto it=best.find(e);
                if(it==best.end())best[e]=k;else it->second=std::min(it->second,k);
            }
        }
        for(int rank:{0,1,7,nk-1,nk,63})for(int t=0;t<nt;++t)for(int k=0;k<nk;++k) {
            const int e=selected[t*is+k];
            const bool expected=rank>0 && rank<nk && k>=rank && (best.count(e)==0 || best[e]>=rank);
            const bool actual=ggml_dsv4f_tail_only(e,k,rank,nk,nt,selected.data(),is*4,weights.data(),ws*4,wts*4);
            require(actual==expected);++checked;
        }
    }
    std::printf("Tail skip: default boundary, cross-token protection, masked local zero, strided IDs/weights; %llu oracle comparisons PASS\n",(unsigned long long)checked);
}
