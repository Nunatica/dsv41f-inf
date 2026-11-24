#include "engram.h"
#include "engram-fp8.h"
#include "direct-weights.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-dsv4f-timeline.h"
#include <cfenv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

struct dsv4f_engram_async::state {
    struct slot {
        state * owner;
        int index;
        ggml_backend_buffer_t buffer=nullptr;
        std::shared_ptr<dsv4f_engram_buffer> shared_buffer;
        ggml_dsv4f_engram_transfer transfer{};
        bool ready=false;
        double read_us=0;
        std::exception_ptr error;
        ~slot(){if(buffer && !shared_buffer)ggml_backend_buffer_free(buffer);}
    };
    const dsv4f_engram & reader;
    const int nt,width;
    const bool packed;
    const bool direct=[] {const char * v=std::getenv("DSV4F_ENGRAM_DIRECT_OUTPUT");return !v || !std::strcmp(v,"1");}();
    std::shared_ptr<dsv4f_engram_prefetch> prefetch;
    const bool profile=[] {const char * v=std::getenv("DSV4F_ENGRAM_ASYNC_PROFILE");return v && !std::strcmp(v,"1");}();
    static double now_us(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
    std::vector<std::unique_ptr<slot>> slots;
    std::mutex mutex;
    std::condition_variable cv;
    bool stopping=false,busy=false;
    std::vector<int32_t> history;
    std::shared_ptr<dsv4f_engram_prefetch::job> pending;
    std::fenv_t environment;
    std::thread worker;

    state(const dsv4f_engram & r,int n,int w,int count,std::shared_ptr<dsv4f_engram_prefetch> pool):reader(r),nt(n),width(w),packed(r.packed(n)),prefetch(std::move(pool)),slots(count),worker([this]{run();}){}
    ~state(){
        {std::unique_lock<std::mutex> lock(mutex);stopping=true;cv.notify_all();}
        worker.join();
    }
    void run(){
        std::unique_lock<std::mutex> lock(mutex);
        for(;;){
            cv.wait(lock,[&]{return busy||stopping;});
            if(!busy && stopping)return;
            std::fesetenv(&environment);
            lock.unlock();
            // One worker preserves table ordering and outstanding I/O depth.
            // Each completed table can be consumed without waiting for later ones.
            for(auto & p:slots)if(p){
                std::exception_ptr error;
                const double started=profile?now_us():0;
                try {
                    dsv4f_timeline::scope span(p->index==0?"v41 engram/read slot0":"v41 engram/read later");
                    if(packed) {
                        std::vector<uint8_t> rows;
                        if(pending)dsv4f_engram_prefetch::take_packed(pending,p->index,rows);
                        else reader.read_packed(p->index,history,nt,rows);
                        if(rows.size()!=reader.packed_bytes(nt))throw std::runtime_error("Engram packed size mismatch");
                        std::memcpy(ggml_backend_buffer_get_base(p->buffer),rows.data(),rows.size());
                    } else if(direct && nt>4) {
                        auto * target=static_cast<float *>(ggml_backend_buffer_get_base(p->buffer));
                        if(pending)dsv4f_engram_prefetch::take_into(pending,p->index,target,size_t(nt)*width);
                        else reader.read_into(p->index,history,nt,target,size_t(nt)*width);
                    } else {
                        std::vector<float> rows;
                        if(pending)dsv4f_engram_prefetch::take(pending,p->index,rows);
                        else reader.read(p->index,history,nt,rows);
                        if(rows.size()!=size_t(nt)*width)throw std::runtime_error("Engram async row size mismatch");
                        std::memcpy(ggml_backend_buffer_get_base(p->buffer),rows.data(),rows.size()*sizeof(float));
                    }
                } catch(...){error=std::current_exception();}
                const double read_us=profile?now_us()-started:0;
                lock.lock();p->read_us=read_us;p->error=error;p->ready=true;cv.notify_all();lock.unlock();
            }
            lock.lock();pending.reset();busy=false;cv.notify_all();
        }
    }
    static void wait(void * opaque){
        auto & s=*(slot *)opaque;auto & self=*s.owner;
        dsv4f_timeline::scope span(s.index==0?"v41 engram/wait slot0":"v41 engram/wait later");
        const double started=self.profile?now_us():0;
        std::unique_lock<std::mutex> lock(self.mutex);
        self.cv.wait(lock,[&]{return s.ready;});
        if(s.error)std::rethrow_exception(s.error);
        if(self.profile)std::fprintf(stderr,"[dsv4f-engram-async] slot=%d tokens=%d bytes=%zu read_us=%.3f wait_us=%.3f\n",
            s.index,self.nt,s.transfer.bytes,s.read_us,now_us()-started);
    }
    static void wait_callback(void * opaque){
        // Runtime stream callbacks cannot propagate C++ exceptions or call HIP.
        try{wait(opaque);}catch(const std::exception & e){
            std::fprintf(stderr,"[dsv4f-engram] asynchronous read failed: %s\n",e.what());std::abort();
        }catch(...){std::fprintf(stderr,"[dsv4f-engram] asynchronous read failed\n");std::abort();}
    }
    static void compute_cpu(ggml_tensor * dst,int ith,int,void * opaque){
        if(ith)return;
        auto & transfer=*(ggml_dsv4f_engram_transfer *)opaque;
        wait(transfer.userdata);
        if(transfer.row_dim) {
            const auto * base=static_cast<const uint8_t *>(transfer.data);
            const auto * lookup=reinterpret_cast<const uint32_t *>(base);
            const auto * rows=base+256*256*sizeof(float);
            auto * out=static_cast<uint32_t *>(dst->data);const int D=transfer.row_dim;
            for(size_t i=0;i<size_t(ggml_nelements(dst));++i){const auto * r=rows+(i/D)*(D+D/32);out[i]=lookup[(unsigned(r[D+(i%D)/32])<<8)|r[i%D]];}
        } else std::memcpy(dst->data,transfer.data,ggml_nbytes(dst));
    }
};

dsv4f_engram_async::dsv4f_engram_async(const dsv4f_engram & r,int nt,int width,int count,std::shared_ptr<dsv4f_engram_prefetch> prefetch):impl(new state(r,nt,width,count,std::move(prefetch))){}
dsv4f_engram_async::~dsv4f_engram_async()=default;
bool dsv4f_engram_async::enabled(int index) const{return bool(impl->slots.at(index));}
ggml_tensor * dsv4f_engram_async::tensor(ggml_context * ctx,ggml_tensor * anchor,int index,ggml_backend_dev_t device){
    auto & s=*impl;auto & p=s.slots.at(index);GGML_ASSERT(!p);
    p=std::make_unique<state::slot>();p->owner=&s;p->index=index;
    auto buft=ggml_backend_dev_host_buffer_type(device);
    if(!buft && ggml_backend_dev_type(device)==GGML_BACKEND_DEVICE_TYPE_CPU)buft=ggml_backend_dev_buffer_type(device);
    if(!buft)throw std::runtime_error("Engram overlap requires pinned host buffers");
    const size_t bytes=s.packed?s.reader.packed_bytes(s.nt):size_t(s.nt)*s.width*sizeof(float);
    if(s.prefetch && s.direct && s.nt>4 && !s.packed)p->shared_buffer=s.prefetch->buffer(s.nt,s.width,index,buft);
    dsv4f_ram_reservation allocation(p->shared_buffer?0:bytes);
    if(!allocation)throw std::runtime_error("RAM budget has no room for Engram pinned rows");
    p->buffer=p->shared_buffer?p->shared_buffer->buffer:ggml_backend_buft_alloc_buffer(buft,bytes);
    if(!p->buffer)throw std::runtime_error("Engram overlap host allocation failed");
    p->transfer={state::wait_callback,p.get(),ggml_backend_buffer_get_base(p->buffer),device,bytes,s.packed?s.reader.row_dim():0};
    // Anchor consumption to this layer's incoming hidden state. This avoids
    // reading early just because the Engram projection is graph-independent.
    ggml_tensor * args[]={anchor};
    auto * dst=ggml_custom_4d(ctx,GGML_TYPE_F32,s.width,s.nt,1,1,args,1,state::compute_cpu,1,&p->transfer);
    dst->op_params[9]=GGML_DSV4F_ENGRAM_TAG;ggml_set_name(dst,"v41_engram_async_rows");return dst;
}
void dsv4f_engram_async::start(const std::vector<int32_t> & history,std::shared_ptr<dsv4f_engram_prefetch::job> pending){
    auto & s=*impl;std::unique_lock<std::mutex> lock(s.mutex);
    s.cv.wait(lock,[&]{return !s.busy;});
    s.history=history;s.pending=std::move(pending);std::fegetenv(&s.environment);
    for(auto & p:s.slots)if(p){p->ready=false;p->error=nullptr;}
    s.busy=true;s.cv.notify_all();
}
