#include "quant_block.h"
#ifdef __aarch64__
#include <arm_sme.h>
#include <algorithm>

namespace stella {
namespace {
struct alignas(64) Weights32 {
    int8_t q[8][64];
    float scale[16],bias[16];
    int32_t sa[16],sb[16];
};

// Each MOPA operand is 16 consecutive four-byte dot-product groups.
// Transpose four 32-bit lanes at a time while still in non-streaming mode.
inline void transpose(uint8x16_t a,uint8x16_t b,uint8x16_t c,uint8x16_t d,
                      int8_t (*to)[64],int offset) {
    auto ab=vzipq_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b));
    auto cd=vzipq_u32(vreinterpretq_u32_u8(c),vreinterpretq_u32_u8(d));
    for(int j=0;j<2;j++) {
        auto x=vreinterpretq_s64_u32(ab.val[j]),y=vreinterpretq_s64_u32(cd.val[j]);
        vst1q_s8(to[2*j]+offset,vreinterpretq_s8_s64(vzip1q_s64(x,y)));
        vst1q_s8(to[2*j+1]+offset,vreinterpretq_s8_s64(vzip2q_s64(x,y)));
    }
}
template<int type>
inline void prepare(const byte *(&row)[16],int g,Weights32 &dest) {
    for(int i=0;i<16;i+=4) {
        qblock::Values a[4];
        for(int j=0;j<4;j++) {
            auto v=qblock::decode<type>(row[i+j],g);
            dest.scale[i+j]=v.scale;
            if constexpr(type==Q4_K || type==Q5_K || type==IQ1_S) dest.bias[i+j]=v.bias;
            if constexpr(type==Q6_K) {dest.sa[i+j]=v.sa;dest.sb[i+j]=v.sb;}
            a[j]=v;
        }
        transpose(a[0].lo,a[1].lo,a[2].lo,a[3].lo,dest.q,i*4);
        transpose(a[0].hi,a[1].hi,a[2].hi,a[3].hi,dest.q+4,i*4);
    }
}

// No helper calls or fixed-width SIMD in the streaming region. ACLE sizeless
// vector types cannot be stored in an array. Keep 16 output vectors live.
#define ROWS(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
template<int type>
__arm_new("za") __arm_locally_streaming __attribute__((noinline,target("sme2")))
static bool multiply(const SmeGroup *input,const Weights32 *weights,int count,float *acc) {
    if(svcntb()!=64) return false;
    auto bytes=svptrue_b8(),p=svptrue_b32();
#define LOAD(i) auto c##i=svld1_f32(p,acc+16*i);
    ROWS(LOAD)
#undef LOAD
    for(int g=0;g<count;g++) {
        auto &w=weights[g];
        auto &x=input[g];
        svzero_za();
#pragma clang loop unroll(full)
        for(int k=0;k<4;k++)
            svmopa_za32_s8_m(0,bytes,bytes,svld1_s8(bytes,w.q[k]),svld1_s8(bytes,x.q[k]));
#pragma clang loop unroll(full)
        for(int k=4;k<8;k++)
            svmopa_za32_s8_m(type==Q6_K?1:0,bytes,bytes,svld1_s8(bytes,w.q[k]),svld1_s8(bytes,x.q[k]));
        auto factor=svld1_f32(p,x.scale);
        auto sum=svld1_f32(p,x.sum);
#define ADD(i,j) { \
            auto z=svget4_s32(low,j); \
            if constexpr(type==Q6_K) \
                z=svmla_n_s32_x(p,svmul_n_s32_x(p,z,w.sa[i]),svget4_s32(high,j),w.sb[i]); \
            auto y=svcvt_f32_s32_x(p,z); \
            auto s=factor; \
            if constexpr(type==Q4_K || type==Q5_K) { \
                y=svmla_n_f32_x(p,svmul_n_f32_x(p,sum,-w.bias[i]),y,w.scale[i]); \
            } else { \
                if constexpr(type==IQ1_S) y=svmla_n_f32_x(p,y,sum,w.bias[i]); \
                s=svmul_n_f32_x(p,s,w.scale[i]); \
            } \
            c##i=svmla_f32_x(p,c##i,s,y); \
        }
#define GROUP(i,j,k,l) { \
            auto low=svread_hor_za32_s32_vg4(0,i); \
            auto high=low; \
            if constexpr(type==Q6_K) high=svread_hor_za32_s32_vg4(1,i); \
            ADD(i,0) ADD(j,1) ADD(k,2) ADD(l,3) \
        }
        GROUP(0,1,2,3) GROUP(4,5,6,7) GROUP(8,9,10,11) GROUP(12,13,14,15)
#undef GROUP
#undef ADD
    }
#define STORE(i) svst1_f32(p,acc+16*i,c##i);
    ROWS(STORE)
#undef STORE
    return true;
}
#undef ROWS

constexpr int chunk=64;
thread_local Weights32 buffer[chunk];

template<int type>
bool rows(const Tensor &w,int begin,int end,const SmeGroup *x,int batch,float *out) {
    int groups=w.cols/32;
    for(int r=begin;r<end;r+=16) {
        const byte *row[16];
        for(int i=0;i<16;i++) row[i]=w.data+w.stride*(r+i);
        // Experimental only. Re-run each block from the same input state.
        // A mismatch discards the entire projection, including other workers.
        alignas(64) float acc[256]={},repeat[256]={};
        for(int g=0;g<groups;g+=chunk) {
            int n=std::min(chunk,groups-g);
            for(int j=0;j<n;j++) prepare<type>(row,g+j,buffer[j]);
            if(!multiply<type>(x+g,buffer,n,acc) || !multiply<type>(x+g,buffer,n,repeat) ||
               __builtin_memcmp(acc,repeat,sizeof(acc))!=0) return false;
        }
        for(int i=0;i<16;i++)
            for(int j=0;j<batch;j++) out[j*w.rows+r+i]=acc[16*i+j];
    }
    return true;
}
} // namespace

bool projectSme2(const Tensor &w,int begin,int end,const SmeGroup *x,int batch,float *out) {
    switch(w.type) {
        case Q8_0: return rows<Q8_0>(w,begin,end,x,batch,out);
        case Q4_K: return rows<Q4_K>(w,begin,end,x,batch,out);
        case Q5_K: return rows<Q5_K>(w,begin,end,x,batch,out);
        case Q6_K: return rows<Q6_K>(w,begin,end,x,batch,out);
        case IQ1_S: return rows<IQ1_S>(w,begin,end,x,batch,out);
        case IQ2_XXS: return rows<IQ2_XXS>(w,begin,end,x,batch,out);
        default:return false;
    }
}
} // namespace stella
#endif
