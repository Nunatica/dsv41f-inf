#include "direct-weights.h"
#include "mirror-policy.h"
#include <atomic>
#include "resident-fit.h"
#include "nlohmann/json.hpp"
#include "ggml-backend-impl.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-dsv4f-routing.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#endif

namespace {
constexpr size_t alignment=4096;
constexpr uint64_t MiB=1ull<<20;
uint64_t process_rss() {
    unsigned long pages=0,resident=0;
    if(FILE * f=std::fopen("/proc/self/statm","r")) {
        const int n=std::fscanf(f,"%lu %lu",&pages,&resident);std::fclose(f);
        if(n==2)return uint64_t(resident)*uint64_t(sysconf(_SC_PAGESIZE));
    }
    throw std::runtime_error("cannot read process RAM usage");
}
// Check every cgroup ancestor: charged GPU/shared/file memory and the
// supervisor are part of the hard limit too, even when absent from our RSS.
// Only used at large runtime-allocation boundaries, not on expert reads.
uint64_t runtime_headroom(uint64_t budget,uint64_t reserve) {
    const auto available=[&](uint64_t limit,uint64_t used) {
        return used<limit && reserve<limit-used?limit-used-reserve:0;
    };
    uint64_t result=available(budget,process_rss());
    std::ifstream groups("/proc/self/cgroup");std::string line;
    while(std::getline(groups,line))if(line.compare(0,3,"0::")==0) {
        auto path=std::filesystem::path("/sys/fs/cgroup")/std::filesystem::path(line.substr(3)).relative_path();
        for(;;path=path.parent_path()) {
            std::ifstream max_file(path/"memory.max"),current_file(path/"memory.current");
            std::string maximum;uint64_t current=0;
            if(max_file>>maximum && maximum!="max" && current_file>>current) {
                try {result=std::min(result,available(std::stoull(maximum),current));}
                catch(const std::exception &){throw std::runtime_error("invalid cgroup RAM limit");}
            }
            if(path=="/sys/fs/cgroup" || path==path.root_path())break;
        }
        break;
    }
    return result;
}
uint64_t env_mib(const char * name,uint64_t fallback) {
    const char * v=std::getenv(name);
    if(!v)return fallback;
    if(!*v)throw std::runtime_error(std::string(name)+" must be an integer in MiB");
    uint64_t n=0;
    for(const char * p=v;*p;++p) {
        if(*p<'0'||*p>'9'||n>(std::numeric_limits<uint64_t>::max()/MiB-(*p-'0'))/10)
            throw std::runtime_error(std::string(name)+" must be a nonnegative integer in MiB");
        n=n*10+(*p-'0');
    }
    return n*MiB;
}
bool prefill_io_enabled(const char * name) {
    const char * value=std::getenv(name);
    if(!value)return dsv4f_ram_budget()!=0;
    if(!std::strcmp(value,"1"))return true;
    if(!std::strcmp(value,"0"))return false;
    throw std::runtime_error(std::string(name)+" must be 0 or 1");
}
bool unlocked_io() {
    static const bool value=[] {
        const char * v=std::getenv("DSV4F_RAM_UNLOCK_IO");
        if(!v || !std::strcmp(v,"1"))return true;
        if(!std::strcmp(v,"0"))return false;
        throw std::runtime_error("DSV4F_RAM_UNLOCK_IO must be 0 or 1");
    }();
    return value;
}
size_t rounded(size_t n) {
    if(n>SIZE_MAX-alignment)throw std::runtime_error("direct I/O size overflow");
    return (n+alignment-1)&~(alignment-1);
}
struct region {
    void * data=MAP_FAILED;
    size_t bytes=0;
    explicit region(size_t n,int prot=PROT_READ|PROT_WRITE):bytes(rounded(n)) {
        data=mmap(nullptr,bytes,prot,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
        if(data==MAP_FAILED)throw std::runtime_error("cannot reserve direct I/O memory");
    }
    ~region(){if(data!=MAP_FAILED)munmap(data,bytes);}
    void populate() {
#if defined(MADV_POPULATE_WRITE)
        if(madvise(data,bytes,MADV_POPULATE_WRITE)==0)return;
        if(errno!=EINVAL && errno!=ENOSYS && errno!=EOPNOTSUPP)
            throw std::runtime_error(std::string("cannot populate preload memory: ")+std::strerror(errno));
#endif
        // Materialize anonymous pages before the reader uses this batch.
        auto * p=static_cast<volatile unsigned char *>(data);
        for(size_t at=0;at<bytes;at+=alignment)p[at]=0;
    }
};
void read_aligned(int fd,void * dst,size_t n,uint64_t off,size_t required) {
    // A short final sector is legal only when every requested payload byte arrived.
    size_t done=0;
    while(done<n) {
        const size_t chunk=std::min<size_t>(n-done,64*MiB);
        ssize_t got=pread(fd,(char*)dst+done,chunk,off+done);
        if(got<0 && errno==EINTR)continue;
        if(got<0)throw std::runtime_error(std::string("O_DIRECT read failed: ")+std::strerror(errno));
        if(got==0 || (size_t(got)<chunk && done+got<required))throw std::runtime_error("truncated direct I/O payload");
        done+=got;
        if(size_t(got)<chunk)break;
    }
}
// Resolve the sidecar beside the requested first shard, before following symlinks.
using mirror_map = std::map<std::string, std::vector<std::filesystem::path>>;
mirror_map model_mirrors(const std::vector<std::string> & paths) {
    const char * enabled = std::getenv("DSV4F_MODEL_MIRRORING");
    if (!enabled || !std::strcmp(enabled, "0")) return {};
    if (std::strcmp(enabled, "1")) throw std::runtime_error("DSV4F_MODEL_MIRRORING must be 0 or 1");
    if (paths.empty()) throw std::runtime_error("model mirroring requires a named GGUF");
    std::filesystem::path manifest(paths.front());
    manifest.replace_extension(".mirror.json");
    mirror_map result;
    try {
        std::ifstream input(manifest);
        if (!input) throw std::runtime_error("cannot open mirror manifest");
        const auto config = nlohmann::json::parse(input);
        if (!config.is_object()) throw std::runtime_error("expected a shard-to-paths object");
        for (const auto & item : config.items()) {
            if (item.key().empty() || std::filesystem::path(item.key()).has_parent_path() || !item.value().is_array())
                throw std::runtime_error("expected shard basename and array of paths");
            for (const auto & value : item.value()) {
                const auto path = value.get<std::string>();
                if (path.empty() || path.find('\0') != std::string::npos) throw std::runtime_error("invalid mirror path");
                result[item.key()].push_back(manifest.parent_path() / path);
            }
        }
        if (result.empty()) throw std::runtime_error("no mirror paths configured");
    } catch (const std::exception & e) {
        throw std::runtime_error(manifest.string() + ": " + e.what());
    }
    return result;
}

// Catch common wrong-shard and incomplete-copy mistakes without scanning hundreds
// of GiB at startup. The operator must supply byte-identical, immutable replicas.
void check_replica(int primary, int replica, const std::filesystem::path & path) {
    struct stat a{}, b{};
    if (fstat(primary, &a) || fstat(replica, &b) || !S_ISREG(b.st_mode) ||
        a.st_size <= 0 || a.st_size != b.st_size)
        throw std::runtime_error("invalid mirror file or size mismatch: " + path.string());
    region original(alignment), copy(alignment);
    const uint64_t size = a.st_size;
    for (uint64_t pos : {uint64_t(0), size/2, size-1}) {
        const uint64_t offset = pos - pos%alignment;
        const size_t bytes = std::min<uint64_t>(alignment, size-offset);
        read_aligned(primary, original.data, alignment, offset, bytes);
        read_aligned(replica, copy.data, alignment, offset, bytes);
        if (std::memcmp(original.data, copy.data, bytes))
            throw std::runtime_error("mirror content mismatch: " + path.string());
    }
}

struct read_metrics {uint64_t requests=0,bytes=0,merged=0;};

// io_submit itself can block on page faults and device queue space. Each
// additional copy gets a persistent submitter with its own thread-local AIO
// context. Reuse the same submitters across shards of a weight buffer.
class mirror_reader {
    using job = std::packaged_task<read_metrics()>;
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<job> jobs;
    bool stopping = false;
    std::thread worker;
public:
    mirror_reader() : worker([this] {
        for (;;) {
            job next;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock, [&] { return stopping || !jobs.empty(); });
                if (jobs.empty()) return;
                next = std::move(jobs.front());
                jobs.pop_front();
            }
            next();
        }
    }) {}
    ~mirror_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_one();
        worker.join();
    }
    template<class F> std::future<read_metrics> submit(F fn) {
        job work(std::move(fn));
        auto result = work.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            jobs.push_back(std::move(work));
        }
        ready.notify_one();
        return result;
    }
};

// Share learning across shard files on the same physical block device.
struct mirror_device {
    std::string key;
    std::mutex mutex;
    dsv4f_mirror_speed speed;
    explicit mirror_device(std::string key):key(std::move(key)){}
    dsv4f_mirror_speed snapshot() {
        std::lock_guard<std::mutex> lock(mutex);return speed;
    }
    void observe(uint64_t bytes,uint64_t ns) {
        std::lock_guard<std::mutex> lock(mutex);speed.observe(bytes,ns);
    }
};
std::string mirror_device_key(int fd) {
    struct stat st{};
    if(fstat(fd,&st))throw std::runtime_error("cannot stat mirror device");
    const std::string partition=std::to_string(major(st.st_dev))+":"+std::to_string(minor(st.st_dev));
    std::error_code error;
    auto path=std::filesystem::canonical("/sys/dev/block/"+partition,error);
    if(!error) {
        if(std::filesystem::exists(path/"partition",error))path=path.parent_path();
        std::ifstream device(path/"dev");
        std::string key;if(device>>key)return key;
    }
    return partition; // Non-block-backed test files and restricted sysfs.
}
struct source {
    std::unique_ptr<region> address;
    struct span {
        uintptr_t begin;size_t bytes,expert;int fd;uint64_t offset;uint32_t file_index;void * routing;
        std::vector<int32_t> expert_ids;
        const std::vector<int> * replicas;
        uint64_t file_offset(size_t local) const {
            return offset+(expert_ids.empty()?local:size_t(expert_ids.at(local/expert))*expert);
        }
    };
    std::map<uintptr_t,span> spans;
    std::vector<int> fds;
    std::map<int, std::vector<int>> replicas; // Stable for the lifetime of all spans and in-flight reads.
    std::vector<std::unique_ptr<mirror_reader>> readers;
    std::map<std::string,std::shared_ptr<mirror_device>> devices;
    std::map<int,std::shared_ptr<mirror_device>> fd_devices;
    std::atomic<uint64_t> mirror_batches{0};
    void register_device(int fd) {
        auto key=mirror_device_key(fd);
        auto & device=devices[key];
        if(!device)device=std::make_shared<mirror_device>(key);
        fd_devices.emplace(fd,device);
    }
    bool closing=false;
    size_t prefetches=0;
    uint64_t sequence=0;
    ~source(){
        readers.clear();
        for(auto & item:devices) {
            const auto sample=item.second->snapshot();
            if(sample.samples)std::fprintf(stderr,"[dsv4f-mirror-device] device=%s bytes=%llu read_ms=%.3f samples=%llu rate_gib_s=%.3f\n",
                item.first.c_str(),(unsigned long long)sample.bytes,sample.ns/1e6,
                (unsigned long long)sample.samples,sample.bytes_per_ns*1e9/(1ull<<30));
        }
        for(int fd:fds)close(fd);
    }
};
struct load {
    std::unique_ptr<region> storage;
    source * owner=nullptr;
    const void * pointer=nullptr;
    size_t users=1;
    bool done=false;
    bool transient=false;
    bool populated=false;
    void * routing=nullptr;
    int expert=0;
    std::exception_ptr error;
    std::condition_variable ready;
};
struct entry {
    std::unique_ptr<region> storage;
    const void * pointer=nullptr;
    size_t users=0;
    size_t bytes=0;
    source * owner=nullptr;
    bool transient=false;
    void * routing=nullptr;
    int expert=0;
    std::list<uintptr_t>::iterator age;
};
struct cache {
    std::mutex mutex;
    std::condition_variable changed;
    std::map<uintptr_t,source*> sources;
    std::map<uintptr_t,entry> entries;
    std::map<uintptr_t,std::shared_ptr<load>> loads;
    std::map<const void*,uintptr_t> leases;
    std::list<uintptr_t> ages;
    struct prefetch_job { source * owner; uintptr_t key; size_t bytes; };
    std::condition_variable prefetch_ready;
    std::deque<prefetch_job> prefetch_queue;
    std::unordered_set<uintptr_t> prefetch_pending;
    std::vector<std::thread> prefetch_workers;
    uint64_t used=0,reserved=0,hits=0,reads=0,bytes=0,evictions=0;
    uint64_t transient_used=0,transient_reserved=0,transient_reads=0,transient_bytes=0;
    uint64_t prefill_io_requests=0,prefill_io_bytes=0,prefill_merged_planes=0;
    uint64_t prefetch_queued=0,prefetch_completed=0,prefetch_dropped=0,prefetch_failed=0;
    uint64_t next_source=0;
    uint64_t runtime_reserved=0;
    uint64_t populated_reserved=0;
    ~cache()=default;
    uint64_t limit() const {
        const uint64_t budget=dsv4f_ram_budget();
        const uint64_t reserve=env_mib("DSV4F_RAM_RESERVE_MIB",1024*MiB);
        if(budget<=reserve)throw std::runtime_error("RAM budget must exceed DSV4F_RAM_RESERVE_MIB");
        uint64_t ceiling=std::min(env_mib("DSV4F_RAM_CACHE_MIB",budget-reserve),budget-reserve);
        // Account for actual process RSS (KV/history, Engram, GPU host buffers, stacks, etc.).
        // mmap/munmap for cache entries returns evicted memory immediately to the OS.
        const uint64_t rss=process_rss(),cache_rss=used+populated_reserved;
        const uint64_t other=rss>cache_rss?rss-cache_rss:0;
        const uint64_t room=budget-reserve>other?budget-reserve-other:0;
        ceiling=std::min(ceiling,room>runtime_reserved?room-runtime_reserved:0);
        return ceiling;
    }
    std::list<uintptr_t>::iterator victim(bool resident_only=false) {
        auto best=ages.end();uint64_t low=UINT64_MAX;size_t rank=0;
        for(auto it=ages.begin();it!=ages.end();++it) {
            const auto & e=entries.at(*it);
            if(e.users || (resident_only && e.transient))continue;
            if(!ggml_dsv4f_routing.count)return it; // Preserve ordinary LRU when disabled.
            const uint64_t score=rank+8*ggml_dsv4f_routing_bonus(ggml_dsv4f_routing_count(e.routing,e.expert));
            if(!score)return it; // No later LRU rank can improve on zero.
            if(score<low){low=score;best=it;}
            if(++rank==128)break;
        }
        return best;
    }
    void erase(std::map<uintptr_t,entry>::iterator it) {
        if(it->second.transient)transient_used-=it->second.storage->bytes;
        else ++evictions;
        used-=it->second.storage->bytes;leases.erase(it->second.pointer);
        ages.erase(it->second.age);entries.erase(it);
    }
    void release_locked(const void * ptr) {
        auto lease=leases.find(ptr);if(lease==leases.end())return;
        auto it=entries.find(lease->second);GGML_ASSERT(it!=entries.end() && it->second.users);
        if(!--it->second.users) {
            if(it->second.transient)erase(it);
            changed.notify_all();
        }
    }
};
// Outlives model/backend static teardown; it contains no allocations after model unload.
cache & pool(){static auto * p=new cache;return *p;}
const void * acquire(const void * ptr,size_t n);
const void * acquire_impl(const void * ptr,size_t n,bool preload);
void release(const void * ptr);
void prefetch_worker() {
    auto & c=pool();
    for(;;) {
        cache::prefetch_job job{};
        {
            std::unique_lock<std::mutex> lock(c.mutex);
            c.prefetch_ready.wait(lock,[&]{return !c.prefetch_queue.empty();});
            job=c.prefetch_queue.front();c.prefetch_queue.pop_front();
        }
        bool ok=false;
        try {const void * p=acquire((const void *)job.key,job.bytes);release(p);ok=true;}
        catch(...) {}
        {
            std::lock_guard<std::mutex> lock(c.mutex);
            c.prefetch_pending.erase(job.key);
            GGML_ASSERT(job.owner->prefetches);--job.owner->prefetches;
            if(ok)++c.prefetch_completed;else ++c.prefetch_failed;
            c.changed.notify_all();
        }
    }
}
void prefetch(const void * ptr,size_t n) {
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    const auto key=(uintptr_t)ptr;
    auto s=c.sources.upper_bound(key);if(s==c.sources.begin())return;--s;
    source * owner=s->second;
    if(key-s->first>=owner->address->bytes || owner->closing)return;
    auto sp=owner->spans.upper_bound(key);if(sp==owner->spans.begin())return;--sp;
    const auto & span=sp->second;const size_t local=key-span.begin;
    if(local>=span.bytes || n!=span.expert || local%span.expert || n>span.bytes-local)return;
    if(c.entries.count(key) || c.loads.count(key) || c.prefetch_pending.count(key))return;
    // Predictions are useful for only the immediately following layer. Keep
    // the newest hints when SSD workers fall behind instead of draining stale
    // layers and displacing demand-loaded experts.
    constexpr size_t queue_limit=96;
    while(c.prefetch_queue.size()>=queue_limit) {
        const auto old=c.prefetch_queue.front();c.prefetch_queue.pop_front();
        c.prefetch_pending.erase(old.key);GGML_ASSERT(old.owner->prefetches);
        --old.owner->prefetches;++c.prefetch_dropped;
    }
    c.prefetch_pending.insert(key);c.prefetch_queue.push_back({owner,key,n});
    ++owner->prefetches;++c.prefetch_queued;
    if(c.prefetch_workers.empty())for(int i=0;i<3;++i)c.prefetch_workers.emplace_back(prefetch_worker);
    c.prefetch_ready.notify_all();
}
const void * acquire(const void * ptr,size_t n) {
    return acquire_impl(ptr,n,false);
}
const void * acquire_impl(const void * ptr,size_t n,bool preload) {
    auto & c=pool();std::unique_lock<std::mutex> lock(c.mutex);
    const auto key=(uintptr_t)ptr;
    auto s=c.sources.upper_bound(key);
    if(s==c.sources.begin())return ptr;
    --s;source * owner=s->second;
    if(key-s->first>=owner->address->bytes)return ptr;
    if(owner->closing)throw std::runtime_error("direct weight source is closing");
    auto sp=owner->spans.upper_bound(key);
    if(sp==owner->spans.begin())throw std::runtime_error("invalid direct weight address");
    --sp;const auto & span=sp->second;
    const size_t local=key-span.begin;
    if(local>=span.bytes || n!=span.expert || local%span.expert || n>span.bytes-local)
        throw std::runtime_error("direct weights must be leased one complete expert plane at a time");
    auto it=c.entries.find(key);
    if(it!=c.entries.end()) {
        ++it->second.users;++c.hits;c.ages.splice(c.ages.end(),c.ages,it->second.age);
        return it->second.pointer;
    }
    auto loading=c.loads.find(key);
    if(loading!=c.loads.end()) {
        auto request=loading->second;++request->users;
        request->ready.wait(lock,[&]{return request->done;});
        if(request->error)std::rethrow_exception(request->error);
        ++c.hits;
        return request->pointer;
    }
    const uint64_t offset=span.file_offset(local);
    const size_t delta=offset%alignment,total=rounded(delta+n);
    const uint64_t cap=c.limit();
    // Startup fills only unused room. Never scan/evict the already loaded
    // prefix just to replace it with later weights when the cache is full.
    if(preload && (total>cap || c.used>cap-total || c.reserved>cap-total-c.used))return nullptr;
    if(total>cap)throw std::runtime_error("RAM budget has no room for an expert plane; reduce context/batch or reserve");
    while(c.used>cap-total || c.reserved>cap-total-c.used) {
        auto victim=c.victim();
        if(victim==c.ages.end())throw std::runtime_error("RAM expert cache is exhausted by active leases");
        c.erase(c.entries.find(*victim));
    }
    auto storage=std::make_unique<region>(total);
    if(!unlocked_io()) {
        read_aligned(span.fd,storage->data,total,offset-delta,delta+n);
        const void * output=(char*)storage->data+delta;
        c.ages.push_back(key);
        entry e;e.storage=std::move(storage);e.pointer=output;e.users=1;e.bytes=n;e.owner=owner;e.routing=span.routing;e.expert=int(local/span.expert);e.age=std::prev(c.ages.end());
        c.entries.emplace(key,std::move(e));c.leases.emplace(output,key);c.used+=total;++c.reads;c.bytes+=total;
        if(c.reads%4096==0)std::fprintf(stderr,"[dsv4f-ram] resident=%.2f MiB hit=%llu reads=%llu direct_mib=%.2f evictions=%llu\n",c.used/double(MiB),(unsigned long long)c.hits,(unsigned long long)c.reads,c.bytes/double(MiB),(unsigned long long)c.evictions);
        return output;
    }
    auto request=std::make_shared<load>();request->storage=std::move(storage);request->owner=owner;
    c.loads.emplace(key,request);c.reserved+=total;
    lock.unlock();
    try {read_aligned(span.fd,request->storage->data,total,offset-delta,delta+n);}
    catch(...) {request->error=std::current_exception();}
    lock.lock();c.reserved-=total;
    if(request->error) {
        request->storage.reset();request->done=true;c.loads.erase(key);
        lock.unlock();request->ready.notify_all();c.changed.notify_all();
        std::rethrow_exception(request->error);
    }
    const void * output=(char*)request->storage->data+delta;
    c.ages.push_back(key);
    entry e;e.storage=std::move(request->storage);e.pointer=output;e.users=request->users;e.bytes=n;e.owner=owner;e.routing=span.routing;e.expert=int(local/span.expert);e.age=std::prev(c.ages.end());
    c.entries.emplace(key,std::move(e));c.leases.emplace(output,key);c.used+=total;++c.reads;c.bytes+=total;
    request->pointer=output;request->done=true;c.loads.erase(key);
    if(c.reads%4096==0)std::fprintf(stderr,"[dsv4f-ram] resident=%.2f MiB hit=%llu reads=%llu direct_mib=%.2f evictions=%llu\n",c.used/double(MiB),(unsigned long long)c.hits,(unsigned long long)c.reads,c.bytes/double(MiB),(unsigned long long)c.evictions);
    lock.unlock();request->ready.notify_all();c.changed.notify_all();
    return output;
}
void release(const void * ptr) {
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    c.release_locked(ptr);
}

struct batch_read {
    uintptr_t key;
    std::shared_ptr<load> request;
    int fd;
    uint64_t offset;
    size_t delta,bytes,required;
    const std::vector<int> * replicas;
};
read_metrics read_lane(const batch_read * reads,size_t count,bool ordered) {
    read_metrics metrics;
    if(!count)return metrics;
#if defined(__linux__) && defined(__NR_io_setup) && defined(__NR_io_submit) && defined(__NR_io_getevents) && defined(__NR_io_destroy)
    struct aio_state {
        aio_context_t context=0;
        aio_state(){if(syscall(__NR_io_setup,128,&context)<0)context=0;}
        void drain(){if(context){syscall(__NR_io_destroy,context);context=0;}}
        ~aio_state(){drain();}
    };
    thread_local aio_state aio;
    if(aio.context && count>1 && count<=128) {
        std::vector<size_t> order(count);for(size_t i=0;i<count;++i)order[i]=i;
        if(ordered)std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b) {
            return std::tie(reads[a].fd,reads[a].offset)<std::tie(reads[b].fd,reads[b].offset);
        });
        struct operation {
            std::vector<size_t> indices;
            std::vector<iovec> vectors;
            uint64_t offset=0;size_t bytes=0,required=0;
        };
        std::vector<operation> operations;operations.reserve(count);
        for(size_t i:order) {
            const auto & r=reads[i];size_t overlap=0;
            bool merge=false;
            if(ordered && !operations.empty()) {
                const auto & op=operations.back();const auto & last=reads[op.indices.back()];
                const uint64_t end=op.offset+op.bytes;
                merge=r.fd==last.fd && r.offset>=last.offset && r.offset<=end &&
                    r.offset+r.bytes>end && end-r.offset<=alignment &&
                    r.offset+r.bytes-op.offset<=64*MiB;
                if(merge)overlap=size_t(end-r.offset);
            }
            if(!merge){operations.emplace_back();operations.back().offset=r.offset;}
            auto & op=operations.back();op.indices.push_back(i);
            op.vectors.push_back({(char*)r.request->storage->data+overlap,r.bytes-overlap});
            op.bytes+=r.bytes-overlap;
            op.required=std::max<uint64_t>(op.required,r.offset+r.required-op.offset);
        }
        const size_t jobs=operations.size();
        std::vector<iocb> blocks(jobs);std::vector<iocb*> pointers(jobs);
        std::vector<io_event> events(jobs);
        for(size_t i=0;i<jobs;++i) {
            const auto & op=operations[i];const auto & r=reads[op.indices.front()];auto & b=blocks[i];
            b.aio_data=i;b.aio_fildes=r.fd;b.aio_offset=op.offset;
            if(op.indices.size()>1) {
                b.aio_lio_opcode=IOCB_CMD_PREADV;b.aio_buf=(uintptr_t)op.vectors.data();b.aio_nbytes=op.vectors.size();
            } else {
                b.aio_lio_opcode=IOCB_CMD_PREAD;b.aio_buf=(uintptr_t)r.request->storage->data;b.aio_nbytes=r.bytes;
            }
            pointers[i]=&b;
        }
        size_t submitted=0;
        while(submitted<jobs) {
            const long n=syscall(__NR_io_submit,aio.context,jobs-submitted,pointers.data()+submitted);
            if(n>0){submitted+=size_t(n);continue;}
            if(n<0 && errno==EINTR)continue;
            break; // Drain submitted work, then pread any unsubmitted requests.
        }
        size_t completed=0;
        while(completed<submitted) {
            const long n=syscall(__NR_io_getevents,aio.context,1,submitted-completed,events.data()+completed,nullptr);
            if(n>0){completed+=size_t(n);continue;}
            if(n<0 && errno==EINTR)continue;
            const int error=errno;
            aio.drain(); // Never free a cache allocation while the kernel owns it.
            throw std::runtime_error(std::string("expert batch completion failed: ")+std::strerror(error));
        }
        for(size_t k=0;k<submitted;++k) {
            const auto & event=events[k];const size_t i=event.data;
            if(i>=jobs || event.res<0 || uint64_t(event.res)<operations[i].required)
                throw std::runtime_error(event.res<0?std::string("expert batch O_DIRECT read failed: ")+std::strerror(int(-event.res)):"truncated expert batch payload");
        }
        if(submitted) {
            static std::once_flag announced;std::call_once(announced,[&]{
                std::fprintf(stderr,"[dsv4f-ram-batch] reader=linux-aio depth=%zu destination=cache\n",submitted);
            });
            for(size_t i=0;i<submitted;++i) {
                const auto & op=operations[i];++metrics.requests;metrics.bytes+=op.bytes;metrics.merged+=op.indices.size()-1;
                // Adjacent unaligned planes share an aligned sector. Read it
                // once into the preceding allocation, then copy that prefix.
                for(size_t j=1;j<op.indices.size();++j) {
                    const auto & a=reads[op.indices[j-1]], & b=reads[op.indices[j]];
                    const size_t overlap=a.offset+a.bytes-b.offset;
                    if(overlap)std::memcpy(b.request->storage->data,
                        (char*)a.request->storage->data+b.offset-a.offset,overlap);
                }
            }
            for(size_t i=submitted;i<jobs;++i)for(size_t k:operations[i].indices) {
                const auto & r=reads[k];read_aligned(r.fd,r.request->storage->data,r.bytes,r.offset,r.required);
                ++metrics.requests;metrics.bytes+=r.bytes;
            }
            return metrics;
        }
    }
#endif
    for(size_t i=0;i<count;++i) {
        read_aligned(reads[i].fd,reads[i].request->storage->data,reads[i].bytes,reads[i].offset,reads[i].required);
        ++metrics.requests;metrics.bytes+=reads[i].bytes;
    }
    return metrics;
}

read_metrics read_mirror_lane(const batch_read * reads,size_t count,bool ordered) {
    const auto start=std::chrono::steady_clock::now();
    const auto result=read_lane(reads,count,ordered);
    const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
    // A lane can contain spans from more than one shard. Normally these share
    // a device. Attribute each device's bytes over this lane's service interval.
    std::map<std::shared_ptr<mirror_device>,uint64_t> bytes;
    for(size_t i=0;i<count;++i) {
        const auto & devices=reads[i].request->owner->fd_devices;
        const auto found=devices.find(reads[i].fd);
        if(found!=devices.end())bytes[found->second]+=reads[i].bytes;
    }
    for(auto & item:bytes)item.first->observe(item.second,elapsed);
    return result;
}

read_metrics read_batch(const batch_read * reads, size_t count, bool ordered=false) {
    if (count < 2 || std::none_of(reads, reads+count, [](const batch_read & r){return r.replicas != nullptr;}))
        return read_lane(reads, count, ordered);

    // Partition each shard by aligned bytes in physical order. Keep adjacent
    // planes together for PREADV. Only descriptors are copied, never payloads.
    std::vector<batch_read> sorted(reads, reads+count);
    std::sort(sorted.begin(), sorted.end(), [](const batch_read & a, const batch_read & b) {
        return std::tie(a.fd,a.offset) < std::tie(b.fd,b.offset);
    });
    std::vector<std::vector<batch_read>> lanes(1);
    for (size_t begin = 0; begin < count;) {
        const auto * files = sorted[begin].replicas;
        size_t end = begin;
        uint64_t total = 0;
        while (end < count && sorted[end].fd == sorted[begin].fd)
            total += sorted[end++].bytes;
        const size_t n=files?std::min(files->size(),end-begin):1;
        if(lanes.size()<n)lanes.resize(n);
        std::vector<size_t> sizes;std::vector<double> rates(n,1.);
        for(size_t i=begin;i<end;++i)sizes.push_back(sorted[i].bytes);
        auto * owner=sorted[begin].request->owner;
        if(files)for(size_t i=0;i<n;++i)
            rates[i]=owner->fd_devices.at((*files)[i])->snapshot().bytes_per_ns;
        const auto weights=dsv4f_mirror_weights(rates);
        const auto assignment=dsv4f_mirror_partition(sizes,weights);
        if(files) {
            const uint64_t batch=++owner->mirror_batches;
            if(batch==1 || batch%128==0) {
                const double sum=std::accumulate(weights.begin(),weights.end(),0.);
                for(size_t i=0;i<n;++i)
                    std::fprintf(stderr,"[dsv4f-mirror-share] batch=%llu device=%s share=%.4f rate_gib_s=%.3f\n",
                        (unsigned long long)batch,owner->fd_devices.at((*files)[i])->key.c_str(),
                        weights[i]/sum,rates[i]*1e9/(1ull<<30));
            }
        }
        for(size_t i=begin;i<end;++i) {
            auto & r=sorted[i];const size_t lane=assignment[i-begin];
            if(files)r.fd=(*files)[lane];
            lanes[lane].push_back(std::move(r));
        }
        begin = end;
    }

    std::vector<std::future<read_metrics>> pending;
    pending.reserve(lanes.size()-1);
    read_metrics result;
    std::exception_ptr error;
    try {
        for (size_t i = 1; i < lanes.size(); ++i) {
            const auto & lane = lanes[i];
            auto & reader = lane.front().request->owner->readers.at(i-1);
            pending.push_back(reader->submit([data=lane.data(), size=lane.size(), ordered] {
                return read_mirror_lane(data, size, ordered);
            }));
        }
        result = read_mirror_lane(lanes[0].data(), lanes[0].size(), ordered);
    } catch (...) { error = std::current_exception(); }

    // Drain every submitted read before the caller can release storage or
    // expose any part of the batch to cache consumers, including on failure.
    for (auto & future : pending) {
        try {
            const auto m = future.get();
            result.requests += m.requests;
            result.bytes += m.bytes;
            result.merged += m.merged;
        } catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
    return result;
}

struct preload_plane {uintptr_t pointer;size_t bytes;intptr_t count;};
void preload_pipelined(const std::vector<preload_plane> & planes,dsv4f_preload_result & result,
                      uint64_t batch_limit,uint64_t initial_bytes) {
    auto & c=pool();
    using batch=std::vector<batch_read>;
    auto complete=[&](const std::shared_ptr<batch> & reads,std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(c.mutex);
        for(const auto & r:*reads) {
            auto & request=*r.request;
            if(request.populated){c.populated_reserved-=r.bytes;request.populated=false;}
            c.reserved-=r.bytes;
            if(error) {request.error=error;request.storage.reset();}
            else {
                const void * output=(char*)request.storage->data+r.delta;c.ages.push_back(r.key);
                entry e;e.storage=std::move(request.storage);e.pointer=output;e.users=request.users;
                e.bytes=r.required-r.delta;e.owner=request.owner;e.routing=request.routing;e.expert=request.expert;
                e.age=std::prev(c.ages.end());c.entries.emplace(r.key,std::move(e));c.leases.emplace(output,r.key);
                c.used+=r.bytes;++c.reads;c.bytes+=r.bytes;request.pointer=output;
                c.release_locked(output); // Drop only the preload's own lease.
            }
            request.done=true;c.loads.erase(r.key);request.ready.notify_all();
        }
        c.changed.notify_all();
    };
    std::shared_ptr<batch> prepared;
    std::future<size_t> reader;
    const auto start=std::chrono::steady_clock::now();auto progress=start;
    try {
        size_t next=0,batches=0;
        while(next<planes.size() && !result.budget_limited) {
            prepared=std::make_shared<batch>();prepared->reserve(128);uint64_t allocated=0;
            while(next<planes.size() && prepared->size()<128 && (prepared->empty() || allocated<batch_limit)) {
                const auto plane=planes[next];
                std::unique_lock<std::mutex> lock(c.mutex);
                const auto key=plane.pointer;
                auto it=c.entries.find(key);
                if(it!=c.entries.end()) {
                    ++c.hits;c.ages.splice(c.ages.end(),c.ages,it->second.age);++result.planes;++next;continue;
                }
                auto loading=c.loads.find(key);
                if(loading!=c.loads.end()) {
                    auto request=loading->second;++request->users;
                    request->ready.wait(lock,[&]{return request->done;});
                    if(request->error)std::rethrow_exception(request->error);
                    ++c.hits;c.release_locked(request->pointer);++result.planes;++next;continue;
                }
                auto source_it=c.sources.upper_bound(key);
                if(source_it==c.sources.begin())throw std::runtime_error("missing preload source");
                auto * owner=std::prev(source_it)->second;
                if(owner->closing)throw std::runtime_error("preload source is closing");
                auto span_it=owner->spans.upper_bound(key);
                if(span_it==owner->spans.begin())throw std::runtime_error("missing preload span");
                const auto & span=std::prev(span_it)->second;
                const size_t local=key-span.begin;
                if(local>=span.bytes || plane.bytes!=span.expert || local%span.expert || plane.bytes>span.bytes-local)
                    throw std::runtime_error("invalid preload expert plane");
                const uint64_t offset=span.file_offset(local);
                const size_t delta=offset%alignment,total=rounded(delta+plane.bytes);
                const uint64_t cap=c.limit();
                if(total>cap || c.used>cap-total || c.reserved>cap-total-c.used){result.budget_limited=true;break;}
                if(!prepared->empty() && total>batch_limit-std::min(allocated,batch_limit))break;
                auto request=std::make_shared<load>();request->owner=owner;request->routing=span.routing;
                request->expert=int(local/span.expert);
                c.loads.emplace(key,request);c.reserved+=total;
                prepared->push_back({key,request,span.fd,offset-delta,delta,total,delta+plane.bytes,span.replicas});
                lock.unlock();
                // The preceding batch's reader is in flight while these pages
                // are allocated/populated. Both batches count against the cap.
                request->storage=std::make_unique<region>(total);request->storage->populate();
                lock.lock();request->populated=true;c.populated_reserved+=total;
                allocated+=total;++next;
            }
            if(reader.valid())result.planes+=reader.get();
            if(!prepared->empty()) {
                const auto work=prepared;
                reader=std::async(std::launch::async,[&,work] {
                    try {read_batch(work->data(),work->size());}
                    catch(...){complete(work,std::current_exception());throw;}
                    complete(work,nullptr);return work->size();
                });
                prepared.reset();++batches;
            }
            const auto now=std::chrono::steady_clock::now();
            if(now-progress>=std::chrono::seconds(5)) {
                std::lock_guard<std::mutex> lock(c.mutex);
                std::fprintf(stderr,"[dsv4f-ram-preload] planes=%llu resident=%.2f GiB read=%.2f GiB pipeline_batches=%zu\n",
                    (unsigned long long)result.planes,c.used/double(1ull<<30),(c.bytes-initial_bytes)/double(1ull<<30),batches);
                progress=now;
            }
        }
        if(reader.valid())result.planes+=reader.get();
    } catch(...) {
        const auto error=std::current_exception();
        if(reader.valid())try{reader.get();}catch(...){}
        if(prepared && !prepared->empty())complete(prepared,error);
        throw;
    }
}

void acquire_many_impl(const void * const * pointers,const size_t * sizes,const void ** output,size_t count,bool scan) {
    if(!count)return;
    // Preserve the lock-held diagnostic mode, and keep single-plane calls cheap.
    if(!scan && (count==1 || !unlocked_io())) {
        size_t held=0;
        try{for(;held<count;++held)output[held]=acquire(pointers[held],sizes[held]);}
        catch(...){while(held)release(output[--held]);throw;}
        return;
    }
    struct ticket {const void * pointer=nullptr;std::shared_ptr<load> request;};
    std::vector<ticket> tickets(count);std::vector<batch_read> reads;reads.reserve(count);
    auto & c=pool();std::unique_lock<std::mutex> lock(c.mutex);
    const uint64_t cap=c.limit();
    struct source_guard {
        cache & c;
        std::vector<source*> owners;
        source_guard(cache & p,size_t n):c(p){owners.reserve(n);}
        void retain(source * p){if(std::find(owners.begin(),owners.end(),p)==owners.end()){owners.push_back(p);++p->prefetches;}}
        ~source_guard(){for(auto * p:owners){GGML_ASSERT(p->prefetches);--p->prefetches;}c.changed.notify_all();}
    } sources(c,count);
    uint64_t stream_room=0,resident_cap=cap;
    if(scan) {
        uint64_t batch_bytes=0;
        for(size_t i=0;i<count;++i) {
            if(sizes[i]>SIZE_MAX-alignment)throw std::runtime_error("prefill plane size overflow");
            const size_t n=rounded(sizes[i]+alignment-1);
            if(n>cap || batch_bytes>cap-n)throw std::runtime_error("prefill group exceeds RAM cache budget");
            batch_bytes+=n;
        }
        // Keep a bounded streaming window INSIDE the expert cache allowance.
        // Two groups cover the staging ring; ordinary group=16 needs <1 GiB.
        const uint64_t windows=prefill_io_enabled("DSV4F_PREFILL_IO_PIPELINE")?4:2;
        stream_room=std::min(cap,std::max(windows*batch_bytes,std::min<uint64_t>(1024*MiB,cap/4)));
        resident_cap=cap-stream_room;
        // Reclaim only when existing residency exceeds the new allowance
        // (e.g. first prefill after decode, a smaller budget, larger group/KV).
        while(c.used-c.transient_used+c.reserved-c.transient_reserved>resident_cap) {
            auto victim=c.victim(true);
            if(victim==c.ages.end())break;
            c.erase(c.entries.find(*victim));
        }
    }
    auto rollback=[&] {
        for(auto & t:tickets) {
            if(t.request && !t.request->done){GGML_ASSERT(t.request->users);--t.request->users;continue;}
            const void * p=t.request?t.request->pointer:t.pointer;
            c.release_locked(p);
        }
        c.changed.notify_all();
    };
    auto fail=[&](const batch_read & r,const std::exception_ptr & error) {
        r.request->error=error;r.request->storage.reset();r.request->done=true;
        if(r.request->transient)c.transient_reserved-=r.bytes;
        c.reserved-=r.bytes;c.loads.erase(r.key);r.request->ready.notify_all();
    };
    try {
        for(size_t i=0;i<count;++i) {
            const auto key=(uintptr_t)pointers[i];const size_t n=sizes[i];
            auto s=c.sources.upper_bound(key);
            if(s==c.sources.begin()){tickets[i].pointer=pointers[i];continue;}
            --s;source * owner=s->second;
            if(key-s->first>=owner->address->bytes){tickets[i].pointer=pointers[i];continue;}
            if(owner->closing)throw std::runtime_error("direct weight source is closing");
            sources.retain(owner);
            auto sp=owner->spans.upper_bound(key);
            if(sp==owner->spans.begin())throw std::runtime_error("invalid direct weight address");
            --sp;const auto & span=sp->second;const size_t local=key-span.begin;
            if(local>=span.bytes || n!=span.expert || local%span.expert || n>span.bytes-local)
                throw std::runtime_error("batch weights must be complete expert planes");
            auto it=c.entries.find(key);
            if(it!=c.entries.end()) {
                ++it->second.users;++c.hits;c.ages.splice(c.ages.end(),c.ages,it->second.age);
                tickets[i].pointer=it->second.pointer;continue;
            }
            auto loading=c.loads.find(key);
            if(loading!=c.loads.end()) {
                tickets[i].request=loading->second;++loading->second->users;++c.hits;continue;
            }
            const uint64_t offset=span.file_offset(local);
            const size_t delta=offset%alignment,total=rounded(delta+n);
            if(total>cap)throw std::runtime_error("RAM budget has no room for a batched expert plane");
            while(c.used>cap-total || c.reserved>cap-total-c.used) {
                if(!scan) {
                    auto victim=c.victim();
                    if(victim==c.ages.end())throw std::runtime_error("RAM expert batch is exhausted by active leases");
                    c.erase(c.entries.find(*victim));
                } else {
                    if(c.used-c.transient_used+c.reserved-c.transient_reserved>resident_cap) {
                        auto victim=c.victim(true);
                        if(victim!=c.ages.end()){c.erase(c.entries.find(*victim));continue;}
                    }
                    // Previous groups' copy callbacks can free transient space.
                    // Do not evict the resident scan set to admit these misses.
                    if(c.changed.wait_for(lock,std::chrono::seconds(30))==std::cv_status::timeout)
                        throw std::runtime_error("prefill streaming window exhausted by active leases");
                    if(owner->closing)throw std::runtime_error("direct weight source is closing");
                }
            }
            // A callback/demand thread can acquire this key while a scan waits
            // for streaming space. Recheck before registering a new load.
            it=c.entries.find(key);
            if(it!=c.entries.end()) {
                ++it->second.users;++c.hits;c.ages.splice(c.ages.end(),c.ages,it->second.age);
                tickets[i].pointer=it->second.pointer;continue;
            }
            loading=c.loads.find(key);
            if(loading!=c.loads.end()) {
                tickets[i].request=loading->second;++loading->second->users;++c.hits;continue;
            }
            auto request=std::make_shared<load>();request->storage=std::make_unique<region>(total);request->owner=owner;
            request->routing=span.routing;request->expert=int(local/span.expert);
            request->transient=scan && c.used-c.transient_used+c.reserved-c.transient_reserved+total>resident_cap;
            c.loads.emplace(key,request);c.reserved+=total;tickets[i].request=request;
            if(request->transient)c.transient_reserved+=total;
            reads.push_back({key,request,span.fd,offset-delta,delta,total,delta+n,scan ? span.replicas : nullptr});
        }
    } catch(...) {
        const auto error=std::current_exception();for(const auto & r:reads)fail(r,error);
        rollback();throw;
    }
    std::exception_ptr error;
    read_metrics io;
    const bool ordered=scan && prefill_io_enabled("DSV4F_PREFILL_IO_SORT");
    lock.unlock();
    try {for(size_t i=0;i<reads.size();i+=128) {
        const auto m=read_batch(reads.data()+i,std::min<size_t>(128,reads.size()-i),ordered);
        io.requests+=m.requests;io.bytes+=m.bytes;io.merged+=m.merged;
    }}
    catch(...){error=std::current_exception();}
    lock.lock();
    if(scan){c.prefill_io_requests+=io.requests;c.prefill_io_bytes+=io.bytes;c.prefill_merged_planes+=io.merged;}
    for(const auto & r:reads) {
        if(error){fail(r,error);continue;}
        const void * p=(char*)r.request->storage->data+r.delta;c.ages.push_back(r.key);
        entry e;e.storage=std::move(r.request->storage);e.pointer=p;e.users=r.request->users;e.bytes=r.required-r.delta;
        e.owner=r.request->owner;e.routing=r.request->routing;e.expert=r.request->expert;e.age=std::prev(c.ages.end());e.transient=r.request->transient;
        c.entries.emplace(r.key,std::move(e));c.leases.emplace(p,r.key);
        c.reserved-=r.bytes;c.used+=r.bytes;++c.reads;c.bytes+=r.bytes;
        if(r.request->transient){c.transient_reserved-=r.bytes;c.transient_used+=r.bytes;++c.transient_reads;c.transient_bytes+=r.bytes;}
        r.request->pointer=p;r.request->done=true;c.loads.erase(r.key);r.request->ready.notify_all();
        if(c.reads%4096==0)std::fprintf(stderr,"[dsv4f-ram] resident=%.2f MiB hit=%llu reads=%llu direct_mib=%.2f evictions=%llu\n",c.used/double(MiB),(unsigned long long)c.hits,(unsigned long long)c.reads,c.bytes/double(MiB),(unsigned long long)c.evictions);
    }
    if(error){rollback();std::rethrow_exception(error);}
    for(auto & t:tickets)if(t.request) {
        t.request->ready.wait(lock,[&]{return t.request->done;});
        if(t.request->error){rollback();std::rethrow_exception(t.request->error);}
    }
    for(size_t i=0;i<count;++i)output[i]=tickets[i].request?tickets[i].request->pointer:tickets[i].pointer;
    c.changed.notify_all();
}
void acquire_many(const void * const * p,const size_t * n,const void ** out,size_t count) {
    acquire_many_impl(p,n,out,count,false);
}
void acquire_prefill(const void * const * p,const size_t * n,const void ** out,size_t count) {
    acquire_many_impl(p,n,out,count,true);
}
void statistics(ggml_dsv4f_host_weights_stats * out) {
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    *out={c.used-c.transient_used,c.transient_used,c.reads,c.bytes,c.evictions,c.transient_reads,c.transient_bytes,
        c.prefill_io_requests,c.prefill_io_bytes,c.prefill_merged_planes};
}
void resident_many(const void * const * pointers,const size_t * sizes,bool * output,size_t count) {
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    for(size_t i=0;i<count;++i) {
        auto it=c.entries.find((uintptr_t)pointers[i]);
        output[i]=it!=c.entries.end() && !it->second.transient && it->second.bytes==sizes[i];
    }
}
void discard(const void * pointer,size_t bytes) {
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    auto it=c.entries.find((uintptr_t)pointer);
    if(it==c.entries.end() || it->second.bytes!=bytes)return;
    if(!it->second.users)c.erase(it);
    else if(!it->second.transient) {
        it->second.transient=true;c.transient_used+=it->second.storage->bytes;
    }
    c.changed.notify_all();
}
void free_buffer(ggml_backend_buffer_t buffer) {
    auto * owner=(source*)buffer->context;
    auto & c=pool();
    {std::unique_lock<std::mutex> lock(c.mutex);owner->closing=true;
        for(auto it=c.prefetch_queue.begin();it!=c.prefetch_queue.end();) {
            if(it->owner==owner) {
                c.prefetch_pending.erase(it->key);GGML_ASSERT(owner->prefetches);
                --owner->prefetches;++c.prefetch_dropped;it=c.prefetch_queue.erase(it);
            } else ++it;
        }
        c.changed.wait(lock,[&] {
            if(owner->prefetches)return false;
            for(const auto & item:c.loads)if(item.second->owner==owner)return false;
            for(const auto & item:c.entries)if(item.second.owner==owner && item.second.users)return false;
            return true;
        });
        for(auto it=c.entries.begin();it!=c.entries.end();) {
            if(it->second.owner==owner){auto old=it++;c.erase(old);}else ++it;
        }
        c.sources.erase((uintptr_t)owner->address->data);
        if(c.sources.empty()) {
            std::fprintf(stderr,"[dsv4f-ram-prefetch] queued=%llu completed=%llu dropped=%llu failed=%llu\n",
                (unsigned long long)c.prefetch_queued,(unsigned long long)c.prefetch_completed,
                (unsigned long long)c.prefetch_dropped,(unsigned long long)c.prefetch_failed);
            ggml_dsv4f_host_weights={};
        }
    }
    delete owner;
}
void * base(ggml_backend_buffer_t b){return ((source*)b->context)->address->data;}
void get_tensor(ggml_backend_buffer_t,const ggml_tensor * t,void * output,size_t off,size_t n) {
    // Unexpected generic tensor uploads cannot dereference the protected descriptor address.
    size_t done=0;
    while(done<n) {
        const size_t eid=(off+done)/t->nb[2],delta=(off+done)%t->nb[2];
        ggml_dsv4f_host_lease lease((char*)t->data+eid*t->nb[2],t->nb[2]);
        const size_t count=std::min(n-done,t->nb[2]-delta);
        std::memcpy((char*)output+done,(const char*)lease.data+delta,count);done+=count;
    }
}
}
uint64_t dsv4f_ram_budget(){return env_mib("DSV4F_RAM_BUDGET_MIB",0);}
bool dsv4f_direct_weights_enabled(){return dsv4f_ram_budget()!=0 && !dsv4f_resident_fit_enabled();}
uint64_t dsv4f_load_pipeline_bytes() {
    const uint64_t bytes=env_mib("DSV4F_LOAD_PIPELINE_MIB",1024*MiB);
    if(bytes>65536*MiB)throw std::runtime_error("DSV4F_LOAD_PIPELINE_MIB must be an integer in 0..65536");
    return bytes;
}
dsv4f_ram_reservation::dsv4f_ram_reservation(uint64_t requested) {
    const uint64_t budget=dsv4f_ram_budget();
    if(!budget || !requested){acquired=true;return;}
    const uint64_t reserve=env_mib("DSV4F_RAM_RESERVE_MIB",1024*MiB);
    if(budget<=reserve || requested>budget-reserve)return;
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    if(c.runtime_reserved>budget-reserve-requested)return;
    const uint64_t pending=requested+c.runtime_reserved;
    if(c.reserved>budget-reserve-pending)return;
    const uint64_t needed=pending+c.reserved;
    uint64_t reclaimed=0;
    for(;;) {
        const uint64_t room=runtime_headroom(budget,reserve);
        if(room>=needed)break;
        const uint64_t deficit=needed-room;uint64_t freed=0;
        while(freed<deficit) {
            const auto victim=c.victim();
            if(victim==c.ages.end()) {
                std::fprintf(stderr,"[dsv4f-ram-reserve] denied: request=%.2f MiB reclaimed=%.2f MiB; no idle experts\n",
                    requested/double(MiB),reclaimed/double(MiB));
                return;
            }
            const auto entry=c.entries.find(*victim);freed+=entry->second.storage->bytes;c.erase(entry);
        }
        reclaimed+=freed;
    }
    c.runtime_reserved+=requested;bytes=requested;acquired=true;
    /*
    std::fprintf(stderr,"[dsv4f-ram-reserve] request=%.2f MiB reclaimed=%.2f MiB reserve=%.2f MiB\n",
        requested/double(MiB),reclaimed/double(MiB),reserve/double(MiB));
    */
}
dsv4f_ram_reservation::~dsv4f_ram_reservation() {
    if(!bytes)return;
    auto & c=pool();std::lock_guard<std::mutex> lock(c.mutex);
    GGML_ASSERT(c.runtime_reserved>=bytes);c.runtime_reserved-=bytes;c.changed.notify_all();
}
dsv4f_preload_result dsv4f_preload_experts() {
    dsv4f_preload_result result;
    const char * enabled=std::getenv("DSV4F_RAM_PRELOAD");
    if(!enabled || !std::strcmp(enabled,"0"))return result;
    if(std::strcmp(enabled,"1"))throw std::runtime_error("DSV4F_RAM_PRELOAD must be 0 or 1");
    if(!dsv4f_direct_weights_enabled())return result;
    auto & c=pool();
    struct source_hold {
        cache & c;
        std::vector<source*> owners;
        ~source_hold() {
            std::lock_guard<std::mutex> lock(c.mutex);
            for(auto * s:owners){GGML_ASSERT(s->prefetches);--s->prefetches;}
            c.changed.notify_all();
        }
    } hold{c,{}};
    struct ordered_span { uint64_t sequence;source::span span; };
    std::vector<ordered_span> spans;
    uint64_t initial_bytes=0;
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        for(const auto & item:c.sources) {
            auto * s=item.second;if(s->closing)continue;
            hold.owners.push_back(s);++s->prefetches;
            for(const auto & item:s->spans)spans.push_back({s->sequence,item.second});
        }
        if(spans.empty())return result;
        initial_bytes=c.bytes;
        std::fprintf(stderr,"[dsv4f-ram-preload] begin: resident=%.2f GiB ceiling=%.2f GiB order=%s O_DIRECT\n",
            c.used/double(1ull<<30),c.limit()/double(1ull<<30),ggml_dsv4f_routing.count?"routing-count,shard,offset":"shard,offset");
    }
    std::sort(spans.begin(),spans.end(),[](const ordered_span & a,const ordered_span & b) {
        return std::tie(a.sequence,a.span.file_index,a.span.offset)<std::tie(b.sequence,b.span.file_index,b.span.offset);
    });
    std::vector<preload_plane> planes;
    for(const auto & item:spans) {
        const auto & span=item.span;
        if(!span.expert || span.bytes%span.expert)throw std::runtime_error("invalid expert geometry for startup preload");
        for(size_t at=0;at<span.bytes;at+=span.expert)
            planes.push_back({span.begin+at,span.expert,ggml_dsv4f_routing_count(span.routing,int(at/span.expert))});
    }
    std::stable_sort(planes.begin(),planes.end(),[](const preload_plane & a,const preload_plane & b){return a.count>b.count;});
    const auto start=std::chrono::steady_clock::now();auto progress=start;
    const uint64_t batch_limit=dsv4f_load_pipeline_bytes();
    if(batch_limit && unlocked_io()) {
        std::fprintf(stderr,"[dsv4f-ram-preload] pipelined allocation/read: batch=%.0f MiB, max_planes=128, depth=2\n",batch_limit/double(MiB));
        preload_pipelined(planes,result,batch_limit,initial_bytes);
    } else for(const auto & plane:planes) {
        const void * p=acquire_impl((const void*)plane.pointer,plane.bytes,true);
        if(!p){result.budget_limited=true;break;}
        release(p);++result.planes;
        const auto now=std::chrono::steady_clock::now();
        if(now-progress>=std::chrono::seconds(5)) {
            std::lock_guard<std::mutex> lock(c.mutex);
            std::fprintf(stderr,"[dsv4f-ram-preload] planes=%llu resident=%.2f GiB read=%.2f GiB\n",
                (unsigned long long)result.planes,c.used/double(1ull<<30),(c.bytes-initial_bytes)/double(1ull<<30));
            progress=now;
        }
    }
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        result.read_bytes=c.bytes-initial_bytes;result.resident_bytes=c.used;
        std::fprintf(stderr,"[dsv4f-ram-preload] complete: planes=%llu read=%.2f GiB resident=%.2f GiB ceiling=%.2f GiB stop=%s elapsed=%.2f s\n",
            (unsigned long long)result.planes,result.read_bytes/double(1ull<<30),result.resident_bytes/double(1ull<<30),
            c.limit()/double(1ull<<30),result.budget_limited?"budget":"all-experts",
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        const char * stats_env=std::getenv("DSV4F_PREFILL_RAM_STATS");
        if(stats_env && !std::strcmp(stats_env,"1"))
            std::fprintf(stderr,"[dsv4f-ram-prefill] layer=preload tokens=0 reads=%llu read_bytes=%llu evictions=%llu transient_reads=%llu transient_read_bytes=%llu resident_bytes=%llu transient_bytes=%llu io_requests=%llu io_bytes=%llu merged_planes=%llu ceiling_bytes=%llu\n",
                (unsigned long long)c.reads,(unsigned long long)c.bytes,(unsigned long long)c.evictions,
                (unsigned long long)c.transient_reads,(unsigned long long)c.transient_bytes,
                (unsigned long long)(c.used-c.transient_used),(unsigned long long)c.transient_used,
                (unsigned long long)c.prefill_io_requests,(unsigned long long)c.prefill_io_bytes,
                (unsigned long long)c.prefill_merged_planes,(unsigned long long)c.limit());
    }
    return result;
}
void dsv4f_direct_read(int fd,void * output,size_t n,uint64_t off) {
    if(!n)return;
    const size_t delta=off%alignment;
    thread_local std::unique_ptr<region> scratch;
    const size_t count=rounded(delta+n);
    if(!scratch || scratch->bytes<count)scratch=std::make_unique<region>(count);
    read_aligned(fd,scratch->data,count,off-delta,delta+n);
    std::memcpy(output,(char*)scratch->data+delta,n);
}
void dsv4f_direct_read_many(const dsv4f_direct_request * requests,size_t count) {
    if(!count)return;
    if(count==1){dsv4f_direct_read(requests[0].fd,requests[0].output,requests[0].bytes,requests[0].offset);return;}
#if defined(__linux__) && defined(__NR_io_setup) && defined(__NR_io_submit) && defined(__NR_io_getevents) && defined(__NR_io_destroy)
    struct aio_state {
        aio_context_t context=0;
        aio_state(){if(syscall(__NR_io_setup,128,&context)<0)context=0;}
        void drain(){if(context){syscall(__NR_io_destroy,context);context=0;}}
        ~aio_state(){drain();}
    };
    thread_local aio_state aio;
    if(aio.context && count<=128) {
        size_t total=0;
        std::vector<size_t> positions(count),deltas(count),sizes(count);
        for(size_t i=0;i<count;++i) {
            deltas[i]=requests[i].offset%alignment;sizes[i]=rounded(deltas[i]+requests[i].bytes);
            positions[i]=total;if(total>SIZE_MAX-sizes[i])throw std::runtime_error("direct I/O batch size overflow");total+=sizes[i];
        }
        thread_local std::unique_ptr<region> batch_storage;
        if(!batch_storage || batch_storage->bytes<total)batch_storage=std::make_unique<region>(total);
        auto * storage=batch_storage.get();
        std::vector<iocb> blocks(count);std::vector<iocb*> pointers(count);
        for(size_t i=0;i<count;++i) {
            auto & b=blocks[i];b.aio_data=i;b.aio_lio_opcode=IOCB_CMD_PREAD;b.aio_fildes=requests[i].fd;
            b.aio_buf=(uintptr_t)((char*)storage->data+positions[i]);b.aio_nbytes=sizes[i];
            b.aio_offset=requests[i].offset-deltas[i];pointers[i]=&b;
        }
        size_t submitted=0;int submit_error=0;
        while(submitted<count) {
            const long n=syscall(__NR_io_submit,aio.context,count-submitted,pointers.data()+submitted);
            if(n>0){submitted+=size_t(n);continue;}
            if(n<0 && errno==EINTR)continue;
            submit_error=n<0?errno:EIO;break;
        }
        if(submitted) {
            std::vector<io_event> events(submitted);size_t completed=0;
            while(completed<submitted) {
                const long n=syscall(__NR_io_getevents,aio.context,1,submitted-completed,events.data()+completed,nullptr);
                if(n>0){completed+=size_t(n);continue;}
                if(n<0 && errno==EINTR)continue;
                const int error=errno;aio.drain();
                throw std::runtime_error(std::string("O_DIRECT batch completion failed: ")+std::strerror(error));
            }
            for(const auto & event:events) {
                const size_t i=event.data;
                if(i>=count || event.res<0 || uint64_t(event.res)<deltas[i]+requests[i].bytes)
                    throw std::runtime_error(event.res<0?std::string("O_DIRECT batch read failed: ")+std::strerror(int(-event.res)):"truncated direct I/O batch payload");
            }
            if(submit_error || submitted!=count)
                throw std::runtime_error(std::string("O_DIRECT batch submit failed: ")+std::strerror(submit_error?submit_error:EIO));
            for(size_t i=0;i<count;++i)std::memcpy(requests[i].output,(char*)storage->data+positions[i]+deltas[i],requests[i].bytes);
            static std::once_flag native_log;std::call_once(native_log,[&]{std::fprintf(stderr,"[dsv4f-ram] O_DIRECT batch reader: linux-aio depth=%zu\n",count);});
            return;
        }
    }
#endif
    static std::once_flag fallback_log;std::call_once(fallback_log,[]{std::fprintf(stderr,"[dsv4f-ram] O_DIRECT batch reader unavailable; using sequential pread\n");});
    for(size_t i=0;i<count;++i)dsv4f_direct_read(requests[i].fd,requests[i].output,requests[i].bytes,requests[i].offset);
}
dsv4f_direct_io_stats dsv4f_direct_read_compact(const dsv4f_direct_request * requests,size_t count) {
    if(count>128)throw std::runtime_error("compact direct I/O is limited to 128 requests");
    struct range {int fd;uint64_t offset,end,required;size_t position=0;};
    std::vector<range> pending;pending.reserve(count);
    for(size_t i=0;i<count;++i) {
        const auto & r=requests[i];if(!r.bytes)continue;
        if(r.offset>UINT64_MAX-r.bytes || r.bytes>SIZE_MAX-alignment)
            throw std::runtime_error("compact direct I/O extent overflow");
        const uint64_t off=r.offset-r.offset%alignment;
        const size_t n=rounded(r.offset%alignment+r.bytes);
        if(off>UINT64_MAX-n)throw std::runtime_error("compact direct I/O aligned extent overflow");
        pending.push_back({r.fd,off,off+n,r.offset+r.bytes});
    }
    std::sort(pending.begin(),pending.end(),[](const range & a,const range & b) {
        return std::tie(a.fd,a.offset)<std::tie(b.fd,b.offset);
    });
    std::vector<range> ranges;ranges.reserve(pending.size());
    for(const auto & r:pending) {
        if(!ranges.empty() && ranges.back().fd==r.fd && r.offset<=ranges.back().end) {
            ranges.back().end=std::max(ranges.back().end,r.end);
            ranges.back().required=std::max(ranges.back().required,r.required);
        } else ranges.push_back(r);
    }
    size_t total=0;
    for(auto & r:ranges) {
        const uint64_t bytes=r.end-r.offset;
        if(bytes>SIZE_MAX-total)throw std::runtime_error("compact direct I/O buffer overflow");
        r.position=total;total+=size_t(bytes);
    }
    if(!total)return {};
    region storage(total);std::vector<dsv4f_direct_request> reads;reads.reserve(ranges.size());
    for(const auto & r:ranges)reads.push_back({r.fd,(char*)storage.data+r.position,size_t(r.required-r.offset),r.offset});
    dsv4f_direct_read_many(reads.data(),reads.size());
    for(size_t i=0;i<count;++i) {
        const auto & r=requests[i];if(!r.bytes)continue;
        auto it=std::upper_bound(ranges.begin(),ranges.end(),std::pair<int,uint64_t>{r.fd,r.offset},
            [](const auto & key,const range & span){return key < std::pair<int,uint64_t>{span.fd,span.offset};});
        GGML_ASSERT(it!=ranges.begin());--it;
        GGML_ASSERT(it->fd==r.fd && r.offset+r.bytes<=it->required);
        std::memcpy(r.output,(char*)storage.data+it->position+size_t(r.offset-it->offset),r.bytes);
    }
    return {uint64_t(ranges.size()),uint64_t(total)};
}
namespace {
void * reserve_backend_runtime(size_t bytes) {
    auto token=std::make_unique<dsv4f_ram_reservation>(bytes);
    return *token ? token.release() : nullptr;
}
void release_backend_runtime(void * token) {delete static_cast<dsv4f_ram_reservation *>(token);}
}
ggml_backend_buffer_t dsv4f_direct_weights_buffer(const std::vector<dsv4f_direct_tensor> & tensors,
        const std::vector<std::string> & file_paths) {
    const auto mirrors = model_mirrors(file_paths);
    auto owner=std::make_unique<source>();size_t bytes=0;
    for(const auto & t:tensors)bytes+=rounded(ggml_nbytes(t.tensor));
    owner->address=std::make_unique<region>(bytes,PROT_NONE);
    ggml_backend_buffer_i iface{};iface.free_buffer=free_buffer;iface.get_base=base;iface.get_tensor=get_tensor;
    std::map<int,int> opened;size_t at=0;
    // Prepare everything that can fail before registering the source.
    for(const auto & t:tensors) {
        // Entire quantization tiers can disappear after pruning. They have no
        // source span, but still receive a descriptor address below.
        if(!ggml_nbytes(t.tensor))continue;
        if(!t.expert_ids.empty()) {
            if(t.expert_ids.size()!=size_t(t.tensor->ne[2]))throw std::runtime_error("invalid direct expert map size");
            int32_t previous=-1;
            for(int32_t id:t.expert_ids) {
                if(id<=previous)throw std::runtime_error("invalid direct expert map order");
                previous=id;
            }
        }
        if(!opened.count(t.fd)) {
            const std::string path="/proc/self/fd/"+std::to_string(t.fd);
            const int fd=open(path.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
            if(fd<0)throw std::runtime_error(std::string("cannot open O_DIRECT weight source: ")+std::strerror(errno));
            owner->fds.push_back(fd);opened[t.fd]=fd;
            if (!mirrors.empty()) {
                owner->register_device(fd);
                const auto shard = std::filesystem::path(file_paths.at(t.file_index)).filename().string();
                const auto it = mirrors.find(shard);
                if (it != mirrors.end()) {
                    auto & files = owner->replicas[fd];
                    files.push_back(fd);
                    for (const auto & replica : it->second) {
                        const int copy = open(replica.c_str(), O_RDONLY|O_DIRECT|O_CLOEXEC);
                        if (copy < 0) throw std::runtime_error("cannot open mirror " + replica.string() + ": " + std::strerror(errno));
                        owner->fds.push_back(copy);
                        check_replica(fd, copy, replica);
                        owner->register_device(copy);
                        if (owner->readers.size() < files.size())
                            owner->readers.emplace_back(std::make_unique<mirror_reader>());
                        files.push_back(copy);
                        std::fprintf(stderr, "[dsv4f-mirror] shard=%s replica=%s\n", shard.c_str(), replica.c_str());
                    }
                }
            }
        }
        const auto key=(uintptr_t)owner->address->data+at;
        const int fd = opened.at(t.fd);
        const auto copies = owner->replicas.find(fd);
        owner->spans.emplace(key,source::span{key,ggml_nbytes(t.tensor),t.tensor->nb[2],fd,t.offset,t.file_index,
            ggml_dsv4f_routing_bind(t.tensor),t.expert_ids,copies == owner->replicas.end() ? nullptr : &copies->second});
        at+=rounded(ggml_nbytes(t.tensor));
    }
    if(!owner->replicas.empty())
        std::fprintf(stderr,"[dsv4f-mirror] policy=adaptive initial=equal decode=primary devices=%zu\n",owner->devices.size());
    if (!mirrors.empty() && owner->replicas.empty())
        std::fprintf(stderr, "[dsv4f-mirror] no matching expert shards in this buffer, using originals\n");
    auto & c=pool();
    std::lock_guard<std::mutex> lock(c.mutex);
    (void)c.limit();
    auto * b=ggml_backend_buffer_init(ggml_backend_cpu_buffer_type(),iface,owner.get(),owner->address->bytes);
    at=0;for(const auto & t:tensors){ggml_backend_tensor_alloc(b,t.tensor,(char*)owner->address->data+at);at+=rounded(ggml_nbytes(t.tensor));}
    c.sources.emplace((uintptr_t)owner->address->data,owner.get());
    owner->sequence=c.next_source++;
    ggml_dsv4f_host_weights.acquire=acquire;ggml_dsv4f_host_weights.release=release;ggml_dsv4f_host_weights.prefetch=prefetch;
    ggml_dsv4f_host_weights.acquire_many=acquire_many;
    ggml_dsv4f_host_weights.acquire_prefill=acquire_prefill;ggml_dsv4f_host_weights.statistics=statistics;
    ggml_dsv4f_host_weights.resident_many=resident_many;ggml_dsv4f_host_weights.discard=discard;
    std::fprintf(stderr,"[dsv4f-ram] O_DIRECT expert source: %.2f GiB on SSD, process budget %.2f GiB, cache ceiling %.2f GiB, io_lock=%s\n",bytes/double(1ull<<30),dsv4f_ram_budget()/double(1ull<<30),c.limit()/double(1ull<<30),unlocked_io()?"released":"held");
    ggml_dsv4f_host_weights.reserve_runtime=reserve_backend_runtime;
    ggml_dsv4f_host_weights.release_runtime=release_backend_runtime;
    owner.release();return b;
}
