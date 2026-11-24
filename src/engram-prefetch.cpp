#include "engram.h"
#include "direct-weights.h"
#include <algorithm>
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifdef __SSE__
#include <xmmintrin.h>
#endif

dsv4f_engram_buffer::dsv4f_engram_buffer(ggml_backend_buffer_type_t type,size_t bytes) {
    dsv4f_ram_reservation reservation(bytes);
    if(!reservation)throw std::runtime_error("RAM budget has no room for reusable Engram rows");
    buffer=ggml_backend_buft_alloc_buffer(type,bytes);
    if(!buffer)throw std::runtime_error("Engram reusable host allocation failed");
    const char * profile=std::getenv("DSV4F_ENGRAM_ASYNC_PROFILE");
    if(profile && !std::strcmp(profile,"1"))std::fprintf(stderr,"[dsv4f-engram-buffer] allocated_bytes=%zu\n",bytes);
}
dsv4f_engram_buffer::~dsv4f_engram_buffer(){if(buffer)ggml_backend_buffer_free(buffer);}
float * dsv4f_engram_buffer::data() const {return static_cast<float *>(ggml_backend_buffer_get_base(buffer));}

namespace {
double now_us(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
unsigned fp_control(){
#ifdef __SSE__
    return _mm_getcsr() & ~0x3fu; // Ignore accrued exception status, retain rounding/FTZ/DAZ.
#else
    return 0;
#endif
}
}
struct dsv4f_engram_prefetch::job {
    int nt,pos,seq,round=std::fegetround();
    unsigned control=fp_control();
    std::fenv_t environment{};
    std::vector<int32_t> history;
    std::atomic<bool> cancel{false};
    struct table {bool ready=false;std::vector<float> rows;std::vector<uint8_t> packed;std::shared_ptr<dsv4f_engram_buffer> pinned;std::exception_ptr error;};
    bool packed=false;
    std::vector<table> tables;
    std::mutex mutex;
    std::condition_variable cv;
    job(std::vector<int32_t> h,int n,int p,int s,int count):nt(n),pos(p),seq(s),history(std::move(h)),tables(count){std::fegetenv(&environment);}
    bool matches(const std::vector<int32_t> & h,int n,int p,int s)const{
        return !cancel && nt==n && pos==p && seq==s && history==h && round==std::fegetround() && control==fp_control();
    }
};
struct dsv4f_engram_prefetch::state {
    const dsv4f_engram & reader;
    const int ngram,tables;
    const bool profile=[] {const char * v=std::getenv("DSV4F_ENGRAM_ASYNC_PROFILE");return v && std::atoi(v)==1;}();
    std::mutex mutex;
    std::condition_variable cv;
    struct bank {int nt;std::vector<std::shared_ptr<dsv4f_engram_buffer>> slots;};
    std::deque<bank> banks;
    ggml_backend_buffer_type_t buffer_type=nullptr;
    int width=0;
    const bool direct=[] {const char * v=std::getenv("DSV4F_ENGRAM_DIRECT_OUTPUT");if(v && std::strcmp(v,"0") && std::strcmp(v,"1"))throw std::runtime_error("DSV4F_ENGRAM_DIRECT_OUTPUT must be 0 or 1");return !v || !std::strcmp(v,"1");}();
    std::shared_ptr<dsv4f_engram_buffer> get_buffer(int nt,int slot) {
        auto it=std::find_if(banks.begin(),banks.end(),[&](const bank & b){return b.nt==nt;});
        if(it==banks.end()) {
            if(banks.size()==2)banks.pop_front();
            banks.push_back({nt,std::vector<std::shared_ptr<dsv4f_engram_buffer>>(tables)});it=std::prev(banks.end());
        }
        // Keep at most two sizes pinned across graph rebuilds. Touch the
        // current size before admitting lookahead, so an old tail is evicted.
        if(std::next(it)!=banks.end()){auto bank=std::move(*it);banks.erase(it);banks.push_back(std::move(bank));it=std::prev(banks.end());}
        auto p=it->slots.at(slot);
        if(!p){p=std::make_shared<dsv4f_engram_buffer>(buffer_type,size_t(nt)*width*sizeof(float));it->slots[slot]=p;}
        return p;
    }
    void prepare(const std::shared_ptr<job> & j,bool pin) {
        j->packed=reader.packed(j->nt);
        if(pin && direct && buffer_type && !j->packed)for(int slot=0;slot<tables;++slot)j->tables[slot].pinned=get_buffer(j->nt,slot);
    }
    bool stopping=false;
    std::vector<int32_t> tokens;
    int seq=0,batch=0;
    std::deque<std::shared_ptr<job>> queue;
    std::shared_ptr<job> active,future;
    std::thread worker;
    state(const dsv4f_engram & r,int n,int t):reader(r),ngram(n),tables(t),worker([this]{run();}){}
    void cancel_locked(){
        if(active)active->cancel=true;
        for(auto & j:queue){
            j->cancel=true;
            std::lock_guard<std::mutex> guard(j->mutex);
            for(auto & t:j->tables){t.error=std::make_exception_ptr(std::runtime_error("Engram prefetch cancelled"));t.ready=true;}
            j->cv.notify_all();
        }
        queue.clear();future.reset();
    }
    ~state(){
        {std::lock_guard<std::mutex> lock(mutex);cancel_locked();stopping=true;cv.notify_all();}
        worker.join();
    }
    void run(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            cv.wait(lock,[&]{return stopping || !queue.empty();});
            if(stopping)return;
            auto j=queue.front();queue.pop_front();active=j;lock.unlock();
            std::fesetenv(&j->environment);
            for(int s=0;s<tables;++s){
                std::vector<float> rows;std::vector<uint8_t> packed;std::exception_ptr error;
                const double started=profile?now_us():0;
                try{
                    if(j->cancel)throw std::runtime_error("Engram prefetch cancelled");
                    if(j->packed)reader.read_packed(s,j->history,j->nt,packed,&j->cancel);
                    else if(j->tables[s].pinned)reader.read_into(s,j->history,j->nt,j->tables[s].pinned->data(),size_t(j->nt)*width,&j->cancel);
                    else reader.read(s,j->history,j->nt,rows,nullptr,&j->cancel);
                }
                catch(...){error=std::current_exception();}
                const double read_us=profile?now_us()-started:0;
                {std::lock_guard<std::mutex> guard(j->mutex);auto & t=j->tables[s];t.rows=std::move(rows);t.packed=std::move(packed);t.error=error;t.ready=true;j->cv.notify_all();}
                if(profile)std::fprintf(stderr,"[dsv4f-engram-prefetch-read] pos=%d tokens=%d slot=%d read_us=%.3f cancelled=%d\n",j->pos,j->nt,s,read_us,int(j->cancel.load()));
            }
            lock.lock();active.reset();cv.notify_all();
        }
    }
};
dsv4f_engram_prefetch::dsv4f_engram_prefetch(const dsv4f_engram & r,int n,int t):impl(new state(r,n,t)){}
dsv4f_engram_prefetch::~dsv4f_engram_prefetch()=default;
void dsv4f_engram_prefetch::clear(){
    auto & s=*impl;std::lock_guard<std::mutex> lock(s.mutex);s.cancel_locked();s.tokens.clear();
}
void dsv4f_engram_prefetch::hint(const int32_t * tokens,int count,int seq,int batch){
    if(!tokens || count<=0 || batch<=4){clear();return;}
    auto & s=*impl;std::lock_guard<std::mutex> lock(s.mutex);
    if(s.seq==seq && s.batch==batch && s.tokens.size()==size_t(count) && std::equal(s.tokens.begin(),s.tokens.end(),tokens))return;
    s.cancel_locked();s.tokens.assign(tokens,tokens+count);s.seq=seq;s.batch=batch;
}
std::shared_ptr<dsv4f_engram_prefetch::job> dsv4f_engram_prefetch::begin(const std::vector<int32_t> & history,int nt,int pos,int seq){
    auto & s=*impl;std::lock_guard<std::mutex> lock(s.mutex);
    // No prompt hint means the existing same-batch reader remains in charge.
    if(s.tokens.empty() || nt<=4)return nullptr;
    const bool hit=s.future && s.future->matches(history,nt,pos,seq);
    std::shared_ptr<job> current;
    if(hit){current=std::move(s.future);}
    else{
        s.cancel_locked();
        current=std::make_shared<job>(history,nt,pos,seq,s.tables);s.prepare(current,true);s.queue.push_back(current);
    }
    // Verify the hint's preceding n-gram too; cached/edited prefixes must never
    // seed future history. Actual KV-derived history is authoritative.
    bool known=seq==s.seq && pos>=0 && pos<=int(s.tokens.size())-nt && history.size()==size_t(nt)*s.ngram;
    for(int t=0;known && t<nt;++t)for(int n=0;n<s.ngram;++n){
        const int p=pos+t-n;
        if(history[size_t(t)*s.ngram+n]!=(p<0?-1:s.tokens[p])){known=false;break;}
    }
    const int next=pos+nt;
    const int take=known?std::min(s.batch,int(s.tokens.size())-next):0;
    if(take>4){
        std::vector<int32_t> h(size_t(take)*s.ngram);
        for(int t=0;t<take;++t)for(int n=0;n<s.ngram;++n){const int p=next+t-n;h[size_t(t)*s.ngram+n]=p<0?-1:s.tokens[p];}
        s.future=std::make_shared<job>(std::move(h),take,next,seq,s.tables);
        // Equal-sized batches can reuse a graph's pinned buffer while the
        // current GPU still consumes it. Keep a separate vector in that case.
        s.prepare(s.future,take!=nt);s.queue.push_back(s.future);
    }
    if(s.profile)std::fprintf(stderr,"[dsv4f-engram-prefetch] pos=%d tokens=%d hit=%d next_tokens=%d\n",pos,nt,int(hit),take>4?take:0);
    s.cv.notify_all();return current;
}
void dsv4f_engram_prefetch::take(const std::shared_ptr<job> & j,int slot,std::vector<float> & rows){
    auto & t=j->tables.at(slot);std::unique_lock<std::mutex> lock(j->mutex);
    j->cv.wait(lock,[&]{return t.ready;});
    if(t.error)std::rethrow_exception(t.error);
    if(t.pinned){const size_t count=ggml_backend_buffer_get_size(t.pinned->buffer)/sizeof(float);rows.assign(t.pinned->data(),t.pinned->data()+count);}
    else rows=std::move(t.rows);
}

void dsv4f_engram_prefetch::take_into(const std::shared_ptr<job> & j,int slot,float * rows,size_t count) {
    auto & t=j->tables.at(slot);std::unique_lock<std::mutex> lock(j->mutex);
    j->cv.wait(lock,[&]{return t.ready;});if(t.error)std::rethrow_exception(t.error);
    if(t.pinned) {
        if(ggml_backend_buffer_get_size(t.pinned->buffer)!=count*sizeof(float))throw std::runtime_error("Engram pinned size mismatch");
        if(t.pinned->data()!=rows)std::memcpy(rows,t.pinned->data(),count*sizeof(float));
        const char * profile=std::getenv("DSV4F_ENGRAM_ASYNC_PROFILE");
        if(profile && !std::strcmp(profile,"1"))std::fprintf(stderr,"[dsv4f-engram-direct] tokens=%d slot=%d zero_copy=%d\n",j->nt,slot,int(t.pinned->data()==rows));
    } else {
        if(t.rows.size()!=count)throw std::runtime_error("Engram prefetched size mismatch");
        std::memcpy(rows,t.rows.data(),count*sizeof(float));t.rows.clear();
    }
}
void dsv4f_engram_prefetch::take_packed(const std::shared_ptr<job> & j,int slot,std::vector<uint8_t> & rows) {
    auto & t=j->tables.at(slot);std::unique_lock<std::mutex> lock(j->mutex);
    j->cv.wait(lock,[&]{return t.ready;});if(t.error)std::rethrow_exception(t.error);
    if(!j->packed)throw std::runtime_error("Engram prefetch encoding mismatch");
    rows=std::move(t.packed);
}
std::shared_ptr<dsv4f_engram_buffer> dsv4f_engram_prefetch::buffer(int nt,int width,int slot,ggml_backend_buffer_type_t type) {
    auto & s=*impl;std::lock_guard<std::mutex> lock(s.mutex);
    if(!s.direct || s.reader.packed(nt))return {};
    if(s.buffer_type && (s.buffer_type!=type || s.width!=width))throw std::runtime_error("Engram prefetch buffer type mismatch");
    if(!s.buffer_type){s.buffer_type=type;s.width=width;}return s.get_buffer(nt,slot);
}
