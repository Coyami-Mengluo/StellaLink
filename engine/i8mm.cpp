#include "quant_block.h"
#ifdef __aarch64__
namespace stella {
namespace {
// SMMLA returns [r0·x0, r0·x1, r1·x0, r1·x1]. A packed activation
// contains two adjacent 8-byte spans, one from each token.
inline int8x16_t pair(uint8x16_t x,uint8x16_t y,bool second) {
    auto a=vreinterpretq_s64_u8(x),b=vreinterpretq_s64_u8(y);
    return vreinterpretq_s8_s64(second?vzip2q_s64(a,b):vzip1q_s64(a,b));
}
inline int32x4_t selectRow(int32x4_t x,int32x4_t y,bool second) {
    auto a=vreinterpretq_s64_s32(x),b=vreinterpretq_s64_s32(y);
    return vreinterpretq_s32_s64(second?vuzp2q_s64(a,b):vuzp1q_s64(a,b));
}

template<int type>
void two(const Tensor &t,int begin,int end,const Quad *tiles,float *out) {
    // One SMMLA result already contains all four outputs of a 2×2 tile.
    // No padded tokens, lane reductions or second pair of activations.
    const int groups=t.cols/32;
    for(int r=begin;r<end;r+=2) {
        auto a=t.data+r*t.stride,b=a+t.stride;
        auto acc=vdupq_n_f32(0);
        for(int j=0;j<groups;j++) {
            const auto &x=tiles[j];
            auto u=qblock::decode<type>(a,j),v=qblock::decode<type>(b,j);
            auto s=vmmlaq_s32(vdupq_n_s32(0),pair(u.lo,v.lo,false),vld1q_s8(x.lanes[0]));
            s=vmmlaq_s32(s,pair(u.lo,v.lo,true),vld1q_s8(x.lanes[1]));
            auto z=vmmlaq_s32(qblock::splitScale<type>?vdupq_n_s32(0):s,pair(u.hi,v.hi,false),vld1q_s8(x.lanes[2]));
            z=vmmlaq_s32(z,pair(u.hi,v.hi,true),vld1q_s8(x.lanes[3]));
            if constexpr(qblock::splitScale<type>) {
                auto sa=vcombine_s32(vdup_n_s32(u.sa),vdup_n_s32(v.sa));
                auto sb=vcombine_s32(vdup_n_s32(u.sb),vdup_n_s32(v.sb));
                z=vmlaq_s32(vmulq_s32(s,sa),z,sb);
            }
            auto weight=vcombine_f32(vdup_n_f32(u.scale),vdup_n_f32(v.scale));
            auto bias=vcombine_f32(vdup_n_f32(u.bias),vdup_n_f32(v.bias));
            auto y=vcvtq_f32_s32(z);
            auto scale=vcombine_f32(vld1_f32(x.scale),vld1_f32(x.scale));
            auto sum=vcvtq_f32_s32(vcombine_s32(vld1_s32(x.sum),vld1_s32(x.sum)));
            if constexpr(qblock::affineScale<type>)
                y=vfmaq_f32(vnegq_f32(vmulq_f32(sum,bias)),y,weight);
            else {
                if constexpr(type==IQ1_S) y=vfmaq_f32(y,sum,bias);
                scale=vmulq_f32(scale,weight);
            }
            acc=vfmaq_f32(acc,scale,y);
        }
        auto result=vuzp_f32(vget_low_f32(acc),vget_high_f32(acc));
        vst1_f32(out+r,result.val[0]);
        vst1_f32(out+r+t.rows,result.val[1]);
    }
}

template<int type>
void rows(const Tensor &t,int begin,int end,const Quad *tiles,int batch,float *out) {
    if(batch==2) return two<type>(t,begin,end,tiles,out);
    int groups=t.cols/32,num=(batch+3)/4;
    for(int r=begin;r<end;r+=2) {
        const byte *a=t.data+r*t.stride,*b=a+t.stride;
        float32x4_t sums[2][4]={};
        for(int j=0;j<groups;j++) {
            auto left=qblock::decode<type>(a,j);
            auto right=qblock::decode<type>(b,j);
            int8x16_t w0=pair(left.lo,right.lo,false),w1=pair(left.lo,right.lo,true);
            int8x16_t w2=pair(left.hi,right.hi,false),w3=pair(left.hi,right.hi,true);
            for(int tile=0;tile<num;tile++) {
                const auto &q=tiles[j*num+tile];
                auto p=vmmlaq_s32(vdupq_n_s32(0),w0,vld1q_s8(q.lanes[0]));
                auto s=vmmlaq_s32(vdupq_n_s32(0),w0,vld1q_s8(q.lanes[4]));
                p=vmmlaq_s32(p,w1,vld1q_s8(q.lanes[1]));
                s=vmmlaq_s32(s,w1,vld1q_s8(q.lanes[5]));
                auto x=vmmlaq_s32(qblock::splitScale<type>?vdupq_n_s32(0):p,w2,vld1q_s8(q.lanes[2]));
                auto y=vmmlaq_s32(qblock::splitScale<type>?vdupq_n_s32(0):s,w2,vld1q_s8(q.lanes[6]));
                x=vmmlaq_s32(x,w3,vld1q_s8(q.lanes[3]));
                y=vmmlaq_s32(y,w3,vld1q_s8(q.lanes[7]));
                auto lo=selectRow(x,y,false),hi=selectRow(x,y,true);
                if constexpr(qblock::splitScale<type>) {
                    lo=vmlaq_n_s32(vmulq_n_s32(selectRow(p,s,false),left.sa),lo,left.sb);
                    hi=vmlaq_n_s32(vmulq_n_s32(selectRow(p,s,true),right.sa),hi,right.sb);
                }
                sums[0][tile]=qblock::accumulate<type>(sums[0][tile],q,lo,left.scale,left.bias);
                sums[1][tile]=qblock::accumulate<type>(sums[1][tile],q,hi,right.scale,right.bias);
            }
        }
        for(int row=0;row<2;row++) {
            float tmp[16];
            for(int i=0;i<num;i++) vst1q_f32(tmp+4*i,sums[row][i]);
            for(int i=0;i<batch;i++) out[i*t.rows+r+row]=tmp[i];
        }
    }
}
}
void projectI8mm(const Tensor &t,int begin,int end,const Quad *q,int batch,float *out) {
    switch(t.type) {
#define STELLA_DISPATCH_true(name) case name: return rows<name>(t,begin,end,q,batch,out);
#define STELLA_DISPATCH_false(name)
#define STELLA_TYPE(name,id,values,bytes,fast) STELLA_DISPATCH_##fast(name)
#include "tensor_types.def"
#undef STELLA_TYPE
#undef STELLA_DISPATCH_true
#undef STELLA_DISPATCH_false
    }
    __builtin_trap(); // Math::linear only dispatches formats marked fast.
}
} // namespace stella
#endif
