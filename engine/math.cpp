#include "math.h"
#include <algorithm>
#include <bit>
#include <cmath>
#ifdef _WIN32
#include "windows_math.h"
#else
#include <unistd.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <asm/hwcap.h>
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#endif
namespace stella {

Pool::Pool(int n) {
#ifdef _WIN32
    check(n>=1 && unsigned(n)<=std::max(1u,std::thread::hardware_concurrency()),"线程数超过本机 CPU 核心数");
#else
    check(n>=1 && n<=std::max<long>(sysconf(_SC_NPROCESSORS_CONF),1),"线程数超过本机 CPU 核心数");
#endif
    try {
        for(int i=1;i<n;i++) threads.emplace_back([this,i]{run(i);});
    } catch (...) {
        {std::lock_guard lock(mutex); quitting=true;}
        start.notify_all();
        for(auto &t:threads) t.join();
        throw;
    }
}
Pool::~Pool() {
    {std::lock_guard lock(mutex); quitting=true;}
    start.notify_all();
    for(auto &t:threads) t.join();
}
void Pool::range(int index) {
    int n=int(threads.size())+1;
    int lo=int(int64_t(count)*index/n), hi=int(int64_t(count)*(index+1)/n);
    if(lo<hi) job(lo,hi);
}
void Pool::run(int index) {
    unsigned seen=0;
    std::unique_lock lock(mutex);
    while(true) {
        start.wait(lock,[&]{return quitting || epoch!=seen;});
        if(quitting) return;
        seen=epoch;
        lock.unlock();
        range(index);
        lock.lock();
        if(--pending==0) done.notify_one();
    }
}
void Pool::parallel(int n,std::function<void(int,int)> fn) {
    if(threads.empty() || n<int(threads.size()+1)) {fn(0,n);return;}
    std::unique_lock lock(mutex);
    job=std::move(fn); count=n; pending=int(threads.size()); epoch++;
    lock.unlock();
    start.notify_all();
    range(0);
    lock.lock();
    done.wait(lock,[&]{return !pending;});
    job={};
}
bool hasDot() {
#ifdef __aarch64__
    return (getauxval(AT_HWCAP)&HWCAP_ASIMDDP)!=0;
#else
    return false;
#endif
}
bool hasI8mm() {
#ifdef __aarch64__
    static const bool yes=(getauxval(AT_HWCAP2)&HWCAP2_I8MM)!=0;
    return yes;
#else
    return false;
#endif
}
bool hasSme2() {
#ifdef STELLA_EXPERIMENTAL_SME2
    static const bool supported=[]{
        constexpr unsigned long required=HWCAP2_SME | HWCAP2_SME_I8I32 | HWCAP2_SME2;
        if((getauxval(AT_HWCAP2)&required)!=required) return false;
        int vl=prctl(PR_SME_GET_VL,0,0,0,0);
        return vl>0 && (vl&PR_SME_VL_LEN_MASK)==64;
    }();
    return supported;
#else
    return false;
#endif
}
const char *kernelName(BatchKernel k) {
    switch(k) {
        case BatchKernel::I8mm:return "I8MM";
        case BatchKernel::Sme2:return "SME2";
        case BatchKernel::Dot:return "DotProd";
        default:return "auto";
    }
}
BatchKernel kernelOption(std::string_view name) {
    if(name=="dot") return BatchKernel::Dot;
    if(name=="i8mm") return BatchKernel::I8mm;
    if(name=="sme2") return BatchKernel::Sme2;
    return BatchKernel::Auto;
}
BatchKernel Math::choose(const Tensor &w,int batch) const {
    if(!dot8 || !packBatches || batch<2) return BatchKernel::Dot;
    if(requested==BatchKernel::Auto) {
        // Keep SME2 opt-in. Repeated projections on the target phone showed
        // sporadic mismatches even with one worker and identical inputs.
        if(w.rows%2==0 && hasI8mm()) return BatchKernel::I8mm;
    }
    if(requested==BatchKernel::Sme2 && batch>=4 && w.rows%16==0 && hasSme2()) return BatchKernel::Sme2;
    if(requested==BatchKernel::I8mm && w.rows%2==0 && hasI8mm()) return BatchKernel::I8mm;
    return BatchKernel::Dot;
}
std::string Math::backend() const {
#ifdef _WIN32
    return "CPU · AVX2 · FMA";
#endif
    if(!dot8) return "CPU · FP32";
    std::string s="CPU · DotProd";
    if(i8mmCalls) s+=" · I8MM";
    if(smeCalls) s+=" · SME2";
    return s;
}
float dot(const float *a,const float *b,int n) {
#ifdef _WIN32
    return desktop::dotAvx(a,b,n);
#endif
    float sum=0;
    int j=0;
#ifdef __aarch64__
    float32x4_t s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;
    for(;j+16<=n;j+=16) {
        s0=vfmaq_f32(s0,vld1q_f32(a+j),vld1q_f32(b+j));
        s1=vfmaq_f32(s1,vld1q_f32(a+j+4),vld1q_f32(b+j+4));
        s2=vfmaq_f32(s2,vld1q_f32(a+j+8),vld1q_f32(b+j+8));
        s3=vfmaq_f32(s3,vld1q_f32(a+j+12),vld1q_f32(b+j+12));
    }
    sum=vaddvq_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)));
#endif
    for(;j<n;j++) sum+=a[j]*b[j];
    return sum;
}
void rms(const float *x,const float *w,float *y,int n,float eps) {
    float factor=1.0f/std::sqrt(dot(x,x,n)/n+eps);
    for(int j=0;j<n;j++) y[j]=x[j]*factor*w[j];
}

void quantize32(const float *x,Act *acts,int n) {
        for(int j=0;j<n;j++) {
            auto &a=acts[j];
            const auto v=x+32*j;
            float peak=0;
            for(int k=0;k<32;k++) peak=std::max(peak,std::abs(v[k]));
            a.scale=peak/127.0f;
            const float inv=peak>1e-30f?127.0f/peak:0;
            a.sum=0;
            for(int k=0;k<32;k++) {
                const float a0=v[k]*inv;
                const int q=std::isfinite(a0)?int(std::nearbyint(a0)):0;
                a.quant[k]=int8_t(q); a.sum+=q;
            }
        }
}
void Math::linear(const Tensor &w,const float *x,float *out,int batch) {
    check(batch>=1 && batch<=16,"矩阵批量越界");
    const auto *info=format(w.type);
    check(info && w.cols>0 && w.cols%info->width==0,"无法计算此张量格式");
#ifdef _WIN32
    Floats equivalent;
    if(compareInt8 && w.cols%32==0) {
        const int n=batch*w.cols/32;
        acts.resize(n);
        quantize32(x,acts.data(),n);
        equivalent.resize(n*32);
        for(int j=0;j<n;j++) for(int k=0;k<32;k++)
            equivalent[j*32+k]=acts[j].scale*acts[j].quant[k];
        x=equivalent.data();
    }
    if(w.type==Q8_0) {
        pool.parallel(w.rows,[&](int b,int e){desktop::linearQ8(w,b,e,x,batch,out);});
        return;
    }
#else
    if(dot8 && info->fast) {
        int n=batch*w.cols/32;
        acts.resize(n);
        quantize32(x,acts.data(),n);
        auto kernel=choose(w,batch);
#ifdef STELLA_EXPERIMENTAL_SME2
        if(kernel==BatchKernel::Sme2) {
            int groups=w.cols/32;
            sme.resize(groups);
            for(int g=0;g<groups;g++) {
                for(int i=0;i<16;i++) {
                    auto &a=acts[std::min(i,batch-1)*groups+g];
                    sme[g].scale[i]=a.scale;
                    sme[g].sum[i]=float(a.sum);
                    for(int k=0;k<8;k++) std::memcpy(sme[g].q[k]+4*i,a.quant+4*k,4);
                }
            }
            std::atomic_bool ok=true;
            pool.parallel(w.rows/16,[&](int b,int e){
                if(!projectSme2(w,16*b,16*e,sme.data(),batch,out)) ok=false;
            });
            if(ok) {smeCalls++;return;}
            smeFallbacks++;
            kernel=BatchKernel::Dot;
        }
#endif
        const Quad *matrix=nullptr;
        if(packBatches && (batch>=4 || kernel==BatchKernel::I8mm)) {
            int groups=w.cols/32,tiles=(batch+3)/4;
            packed.resize(tiles*groups);
            for(int g=0;g<groups;g++) for(int t=0;t<tiles;t++) {
                auto &q=packed[g*tiles+t];
                for(int i=0;i<(batch==2?2:4);i++) {
                    const auto &a=acts[std::min(batch-1,t*4+i)*groups+g];
                    q.scale[i]=a.scale; q.sum[i]=a.sum;
                    if(kernel==BatchKernel::I8mm) {
                        for(int j=0;j<4;j++) std::memcpy(q.lanes[(i/2)*4+j]+8*(i%2),a.quant+8*j,8);
                    } else {
                        for(int j=0;j<8;j++) std::memcpy(q.lanes[j]+4*i,a.quant+j*4,4);
                    }
                }
            }
            matrix=packed.data();
        }
        if(kernel==BatchKernel::I8mm) {
            i8mmCalls++;
            pool.parallel(w.rows/2,[&](int b,int e){projectI8mm(w,2*b,2*e,matrix,batch,out);});
        } else {
            dotCalls++;
            pool.parallel(w.rows,[&](int b,int e){project8(w,b,e,acts.data(),matrix,batch,out);});
        }
        return;
    }
#endif
    pool.parallel(w.rows,[&](int b,int e){
        thread_local Floats tmp;
        if(w.type!=F32) tmp.resize(w.cols);
        for(int row=b;row<e;row++) {
            if(w.type!=F32) unpack(w,row,tmp.data());
            const float *d=w.type==F32?w.fp()+size_t(row)*w.cols:tmp.data();
            for(int j=0;j<batch;j++) out[j*w.rows+row]=dot(d,x+j*w.cols,w.cols);
        }
    });
}
} // namespace
