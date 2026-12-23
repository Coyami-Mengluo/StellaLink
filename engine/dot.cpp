#include "math.h"
#include "quant_block.h"
#ifdef __aarch64__
#include <arm_neon.h>
namespace stella {
namespace {
inline int dot16(uint8x16_t a,const int8_t *b) {
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(a),vld1q_s8(b)));
}
inline int dot32(uint8x16_t a,uint8x16_t b,const Act &x) {
    auto z=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(a),vld1q_s8(x.quant));
    return vaddvq_s32(vdotq_s32(z,vreinterpretq_s8_u8(b),vld1q_s8(x.quant+16)));
}
template<int base>
inline int32x4_t times4(const Quad &a,uint8x16_t raw,int32x4_t x=vdupq_n_s32(0)) {
    auto w=vreinterpretq_s8_u8(raw);
    x=vdotq_laneq_s32(x,vld1q_s8(a.lanes[base]),w,0);
    x=vdotq_laneq_s32(x,vld1q_s8(a.lanes[base+1]),w,1);
    x=vdotq_laneq_s32(x,vld1q_s8(a.lanes[base+2]),w,2);
    return vdotq_laneq_s32(x,vld1q_s8(a.lanes[base+3]),w,3);
}
template<int type,bool packed>
void rows(const Tensor &t,int b,int e,const Act *input,const Quad *quads,int n,float *out) {
    const int stride=t.cols/32;
    const int tiles=(n+3)/4;
    for(int r=b;r<e;r++) {
        const byte *p=t.data+t.stride*r;
        float sum[16]={};
        float32x4_t acc[4]={};
        for(int j=0;j<stride;j++) {
            const Act *x=input+j;
            auto add=[&](uint8x16_t a,uint8x16_t c,float scale,float bias=0.f,int sa=1,int sb=1) {
                if constexpr(packed) {
                    for(int tile=0;tile<tiles;tile++) {
                        const auto &q=quads[j*tiles+tile];
                        auto first=times4<0>(q,a);
                        int32x4_t value;
                        if constexpr(qblock::splitScale<type>)
                            value=vmlaq_n_s32(vmulq_n_s32(first,sa),times4<4>(q,c),sb);
                        else value=times4<4>(q,c,first);
                        acc[tile]=qblock::accumulate<type>(acc[tile],q,value,scale,bias);
                    }
                } else {
                    for(int k=0;k<n;k++,x+=stride) {
                        if constexpr(qblock::splitScale<type>)
                            sum[k]+=scale*x->scale*(sa*dot16(a,x->quant)+sb*dot16(c,x->quant+16));
                        else if constexpr(qblock::affineScale<type>)
                            sum[k]+=x->scale*(scale*dot32(a,c,*x)-bias*x->sum);
                        else if constexpr(type==IQ1_S)
                            sum[k]+=scale*x->scale*(dot32(a,c,*x)+bias*x->sum);
                        else sum[k]+=scale*x->scale*dot32(a,c,*x);
                    }
                }
            };
            const auto group=qblock::decode<type>(p,j);
            add(group.lo,group.hi,group.scale,group.bias,group.sa,group.sb);
        }
        if constexpr(packed) for(int tile=0;tile<tiles;tile++) vst1q_f32(sum+tile*4,acc[tile]);
        for(int k=0;k<n;k++) out[k*t.rows+r]=sum[k];
    }
}
}
void project8(const Tensor &t,int b,int e,const Act *x,const Quad *quads,int batch,float *to) {
    auto run=[&]<int type>() {
        if(quads) rows<type,true>(t,b,e,x,quads,batch,to);
        else rows<type,false>(t,b,e,x,nullptr,batch,to);
    };
    switch(t.type) {
#define STELLA_DISPATCH_true(name) case name: return run.template operator()<name>();
#define STELLA_DISPATCH_false(name)
#define STELLA_TYPE(name,id,values,bytes,fast) STELLA_DISPATCH_##fast(name)
#include "tensor_types.def"
#undef STELLA_TYPE
#undef STELLA_DISPATCH_true
#undef STELLA_DISPATCH_false
    }
    __builtin_trap(); // Math::linear only dispatches formats marked fast.
}
} // namespace
#else
namespace stella {
void project8(const Tensor &,int,int,const Act*,const Quad*,int,float*) { __builtin_trap(); }
}
#endif
