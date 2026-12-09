#include "mirror-policy.h"
#include <array>
#include <cstdio>
#include <stdexcept>
static void require(bool b,const char *m){if(!b)throw std::runtime_error(m);}
int main(){
    std::array<dsv4f_mirror_speed,3> disks{};
    auto rates=[&]{std::vector<double> r;for(auto & d:disks)r.push_back(d.bytes_per_ns);return r;};
    auto counts=[](const std::vector<size_t> & v){
        std::array<int,3> r{};for(auto i:v)++r.at(i);return r;
    };
    const std::vector<size_t> planes(70,1<<20);
    const auto initial=counts(dsv4f_mirror_partition(planes,rates()));
    require(*std::max_element(initial.begin(),initial.end())-*std::min_element(initial.begin(),initial.end())<=1,"initial equality");
    disks[0].observe(4<<20,1000000);disks[1].observe(4<<20,2000000);
    require(dsv4f_mirror_weights(rates())==std::vector<double>(3,1.),"partial learning must stay equal");
    disks[2].observe(4<<20,4000000);
    const auto learned=counts(dsv4f_mirror_partition(planes,rates()));
    require(learned==std::array<int,3>{40,20,10},"measured 4:2:1 assignment");
    for(int i=0;i<30;++i)disks[0].observe(4<<20,20000000);
    const auto slowed=counts(dsv4f_mirror_partition(planes,rates()));
    require(slowed[0]<learned[0] && slowed[0]>0,"slow device gets fewer probes");
    for(int i=0;i<30;++i)disks[0].observe(4<<20,1000000);
    require(counts(dsv4f_mirror_partition(planes,rates()))[0]>slowed[0],"device recovers automatically");
    require(counts(dsv4f_mirror_partition({1<<20,1<<20,1<<20},{10000,1,1}))==std::array<int,3>{1,1,1},"no starvation");
    require(dsv4f_mirror_partition({1<<20},{1,2,3})==std::vector<size_t>{0},"single plane");
    require(dsv4f_mirror_partition({},rates()).empty(),"empty");
    const auto before=disks[0].samples;
    disks[0].observe(4096,10);disks[0].observe(4<<20,0);
    require(disks[0].samples==before,"ignore tiny reads/invalid durations");
    const std::vector<size_t> sizes={1,7,2,9,3,8,1,4};
    auto order=dsv4f_mirror_partition(sizes,{4,2,1});
    require(std::is_sorted(order.begin(),order.end()) && order.front()==0 && order.back()==2,"preserve contiguous runs");
    puts("PASS equal start, measured bandwidth, slowdown, recovery, probes, partial batches, physical read ordering");
}
