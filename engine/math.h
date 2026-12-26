#pragma once
#include "gguf.h"
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace stella {
class Pool {
    std::mutex mutex;
    std::condition_variable start,done;
    std::vector<std::thread> threads;
    std::function<void(int,int)> job;
    unsigned epoch=0;
    int pending=0, count=0;
    bool quitting=false;
    void run(int index);
    void range(int index);
public:
    explicit Pool(int n);
    ~Pool();
    void parallel(int n,std::function<void(int,int)> fn);
};

using Half=uint16_t;
inline float halfFloat(Half h) {
    _Float16 v; __builtin_memcpy(&v,&h,sizeof(h)); return float(v);
}
inline Half asHalf(float f) {
    _Float16 v=_Float16(f); Half h; __builtin_memcpy(&h,&v,sizeof(h)); return h;
}
inline float readHalf(const byte *p) {
    Half h; __builtin_memcpy(&h,p,2); return halfFloat(h);
}
float dot(const float *a,const float *b,int n);
void unpack(const Tensor &t, int row, float *dest);
struct alignas(16) Act {
    int8_t quant[32];
    float scale;
    int sum;
};
// Four tokens share a dot-product accumulator. Each 16-byte vector is
// [token][four consecutive features], so SDOT lanes never need horizontal sums.
struct alignas(16) Quad {
    int8_t lanes[8][16];
    float scale[4];
    int32_t sum[4];
};
enum class BatchKernel { Auto, Dot, I8mm, Sme2 };
struct alignas(64) SmeGroup {
    int8_t q[8][64];
    float scale[16],sum[16];
};
bool hasI8mm();
bool hasSme2();
const char *kernelName(BatchKernel k);
BatchKernel kernelOption(std::string_view name);
void projectI8mm(const Tensor &w,int b,int e,const Quad *tiles,int batch,float *out);
bool projectSme2(const Tensor &w,int b,int e,const SmeGroup *groups,int batch,float *out);
void project8(const Tensor &t,int b,int e,const Act *x,const Quad *quads,int batch,float *to);
void quantize32(const float *input,Act *output,int groups);
bool hasDot();
void rms(const float *x,const float *w,float *y,int n,float eps);

class Math {
    std::vector<Act> acts;
    std::vector<Quad> packed;
    std::vector<SmeGroup> sme;
    bool dot8;
    bool packBatches;
    BatchKernel requested;
public:
    Pool pool;
#ifdef _WIN32
    // Use the shader's activation format only for independent GPU validation.
    bool compareInt8=false;
#endif
    uint64_t i8mmCalls=0,smeCalls=0,dotCalls=0,smeFallbacks=0;
    explicit Math(int n,bool reference=false,bool pack=true,BatchKernel kernel=BatchKernel::Auto):
        dot8(!reference && hasDot()),packBatches(pack),requested(kernel),pool(n){}
    BatchKernel choose(const Tensor &w,int batch) const;
    void linear(const Tensor &w,const float *x,float *out,int batch);
    bool fast() const {return dot8;}
    std::string backend() const;
};
} // namespace
