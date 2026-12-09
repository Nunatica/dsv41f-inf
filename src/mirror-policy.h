#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

// Measured service rate, with no hardware-specific initial assumption.
// Keep probing every copy through a minimum of one plane in full batches.
struct dsv4f_mirror_speed {
    double bytes_per_ns=0;
    uint64_t bytes=0,ns=0,samples=0;
    void observe(uint64_t transferred,uint64_t elapsed) {
        if(!elapsed || transferred<(1u<<20))return;
        const double rate=double(transferred)/elapsed;
        bytes+=transferred;ns+=elapsed;
        bytes_per_ns=samples ? .8*bytes_per_ns+.2*rate : rate;
        ++samples;
    }
};
inline std::vector<double> dsv4f_mirror_weights(const std::vector<double> & rates) {
    if(std::any_of(rates.begin(),rates.end(),[](double r){return !(r>0) || !std::isfinite(r);}))
        return std::vector<double>(rates.size(),1.);
    return rates;
}
// Return a lane per plane. Caller sorts by file/offset first. Contiguous runs
// preserve vectored-read merging. A full batch gives every lane at least one
// plane so a temporarily slow disk can recover without manual intervention.
inline std::vector<size_t> dsv4f_mirror_partition(
        const std::vector<size_t> & bytes,const std::vector<double> & rates) {
    if(bytes.empty() || rates.empty())return {};
    const size_t n=std::min(bytes.size(),rates.size());
    auto weights=dsv4f_mirror_weights(rates);weights.resize(n);
    const double weight_sum=std::accumulate(weights.begin(),weights.end(),0.);
    const double total=std::accumulate(bytes.begin(),bytes.end(),0.);
    std::vector<size_t> result;result.reserve(bytes.size());
    double done=0,target=weights[0];size_t lane=0;
    for(size_t i=0;i<bytes.size();++i) {
        if(i && lane+1<n &&
           (done+double(bytes[i])/2>=total*target/weight_sum || bytes.size()-i==n-lane-1)) {
            ++lane;target+=weights[lane];
        }
        result.push_back(lane);done+=bytes[i];
    }
    return result;
}
