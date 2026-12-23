#pragma once
#include "math.h"
#include "third_party/iq_tables.h"
#include "third_party/iq_more.h"
#ifdef __aarch64__
#include <arm_neon.h>

namespace stella::qblock {
// One GGUF quantization group. The K-family formats share a pointer to a
// group of 256 values. Only the eighth sub-group advances that pointer.
template<int type> inline constexpr bool splitScale=type==Q6_K || type==Q3_K || type==IQ2_S || type==IQ2_XS;
template<int type> inline constexpr bool affineScale=type==Q4_K || type==Q5_K || type==Q4_1 || type==Q5_1;

struct Values {
    uint8x16_t lo,hi;
    float scale,bias;
    int sa,sb;
};

template<int type>
inline Values decode(const byte *&p,int j) {
    const auto mask=vdupq_n_u8(15);
    Values result;
    auto add=[&](uint8x16_t a,uint8x16_t b,float s,float bias=0.f,int sa=1,int sb=1) {
        result={a,b,s,bias,sa,sb};
    };
    if constexpr(type==Q8_0 || type==Q8_1 || type==Q8_K) {
        if constexpr(type==Q8_K) {
            int g=j&7;
            auto qs=p+4+g*32;
            float d;__builtin_memcpy(&d,p,4);
            add(vld1q_u8(qs),vld1q_u8(qs+16),d);
            if(g==7) p+=292;
        } else {
            constexpr int start=type==Q8_0?2:4;
            add(vld1q_u8(p+start),vld1q_u8(p+start+16),readHalf(p));
            p+=start+32;
        }
    } else if constexpr(type==Q4_0 || type==Q4_1 || type==Q5_0 || type==Q5_1 ||
                        type==IQ4_XS || type==IQ4_NL || type==MXFP4) {
        constexpr bool extra=type==Q5_0 || type==Q5_1;
        constexpr bool affine=type==Q4_1 || type==Q5_1;
        const int g=j&7;
        const int start=type==IQ4_XS?8+g*16:type==MXFP4?1:(affine?4:2)+(extra?4:0);
        auto raw=vld1q_u8(p+start);
        auto lo=vandq_u8(raw,mask),hi=vshrq_n_u8(raw,4);
        float scale;
        if constexpr(type==MXFP4) {
            uint32_t bits=*p<2?(0x200000u<<*p):(uint32_t(*p-1)<<23);
            __builtin_memcpy(&scale,&bits,4);
        } else scale=readHalf(p);
        if constexpr(type==IQ4_XS || type==IQ4_NL || type==MXFP4) {
            if constexpr(type==IQ4_XS) {
                int l=(p[4+g/2]>>(4*(g&1)))&15;
                int h=(p[2+g/4]>>(2*(g%4)))&3;
                scale*=l+16*h-32;
            }
            auto lut=vreinterpretq_u8_s8(vld1q_s8(type==MXFP4?iq::kvalues_fp4:iq::kvalues_iq4nl));
            lo=vqtbl1q_u8(lut,lo); hi=vqtbl1q_u8(lut,hi);
        } else {
            if constexpr(extra) {
                const byte *top=p+start-4;
                auto expand=[](byte a,byte b) {
                    auto bits=vcreate_u8(0x8040201008040201ull);
                    auto flags=vcombine_u8(vtst_u8(vdup_n_u8(a),bits),vtst_u8(vdup_n_u8(b),bits));
                    return vandq_u8(flags,vdupq_n_u8(16));
                };
                lo=vorrq_u8(lo,expand(top[0],top[1]));
                hi=vorrq_u8(hi,expand(top[2],top[3]));
            }
            if constexpr(!affine) {
                auto offset=vdupq_n_u8(extra?16:8);
                lo=vsubq_u8(lo,offset);hi=vsubq_u8(hi,offset);
            }
        }
        add(lo,hi,scale,affine?-readHalf(p+2):0.f);
        if(type!=IQ4_XS || g==7) p+=start+16;
    } else if constexpr(type==Q1_0 || type==Q2_0) {
        constexpr int groups=type==Q1_0?4:2;
        const int g=j%groups;
        auto packed=p+2+g*(16/groups);
        auto expand=[&](int offset) {
            if constexpr(type==Q1_0) {
                auto bits=vcreate_u8(0x8040201008040201ull);
                auto on=vcombine_u8(vtst_u8(vdup_n_u8(packed[offset]),bits),
                                    vtst_u8(vdup_n_u8(packed[offset+1]),bits));
                return vsubq_u8(vandq_u8(on,vdupq_n_u8(2)),vdupq_n_u8(1));
            } else {
                uint32_t bits;__builtin_memcpy(&bits,packed+offset,4);
                auto raw=vreinterpretq_u8_u32(vdupq_n_u32(bits));
                const uint8x16_t idx={0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
                const int8x16_t shift={0,-2,-4,-6,0,-2,-4,-6,0,-2,-4,-6,0,-2,-4,-6};
                auto q=vshlq_u8(vqtbl1q_u8(raw,idx),shift);
                return vsubq_u8(vandq_u8(q,vdupq_n_u8(3)),vdupq_n_u8(1));
            }
        };
        add(expand(0),expand(8/groups),readHalf(p));
        if(g==groups-1) p+=18;
    } else if constexpr(type==Q3_K || type==TQ2_0) {
        int g=j&7;
        auto raw=p+(type==Q3_K?32:0)+32*(g/4);
        auto expand=[&](int index) {
            auto low=vshlq_u8(vld1q_u8(raw+index),vdupq_n_s8(-2*(g%4)));
            auto q=vandq_u8(low,vdupq_n_u8(3));
            if constexpr(type==TQ2_0) return vsubq_u8(q,vdupq_n_u8(1));
            auto positive=vtstq_u8(vld1q_u8(p+index),vdupq_n_u8(1u<<g));
            return vsubq_u8(q,vbicq_u8(vdupq_n_u8(4),positive));
        };
        if constexpr(type==Q3_K) {
            auto subscale=[&](int i) {
                int l=(p[96+(i&7)]>>(4*(i/8)))&15;
                int h=(p[104+(i&3)]>>(2*(i/4)))&3;
                return l+16*h-32;
            };
            add(expand(0),expand(16),readHalf(p+108),0.f,subscale(2*g),subscale(2*g+1));
        } else add(expand(0),expand(16),readHalf(p+64));
        if(g==7) p+=type==Q3_K?110:66;
    } else if constexpr(type==IQ2_XS || type==IQ2_S || type==IQ3_XXS || type==IQ3_S) {
        int g=j&7;
        uint32_t flags=0;
        if constexpr(type==IQ3_XXS) __builtin_memcpy(&flags,p+66+4*g,4);
        auto cell=[&](int k) {
            int i=g*4+k;
            uint64_t v;
            byte signs;
            if constexpr(type==IQ2_XS) {
                uint16_t bits;__builtin_memcpy(&bits,p+2+2*i,2);
                v=iq::iq2xs_grid[bits&511];
                signs=iq::ksigns_iq2xs[bits>>9];
            } else if constexpr(type==IQ2_S) {
                v=iq::iq2s_grid[p[2+i]+(((p[66+g]>>(2*k))&3)<<8)];
                signs=p[34+i];
            } else if constexpr(type==IQ3_XXS) {
                auto q=p+2+2*i;
                v=iq::iq3xxs_grid[q[0]]|(uint64_t(iq::iq3xxs_grid[q[1]])<<32);
                signs=iq::ksigns_iq2xs[(flags>>(7*k))&127];
            } else {
                auto q=p+2+2*i;
                int h=p[66+g];
                v=iq::iq3s_grid[q[0]|((h<<(8-2*k))&256)]|
                 (uint64_t(iq::iq3s_grid[q[1]|((h<<(7-2*k))&256)])<<32);
                signs=p[74+i];
            }
            auto negative=vtst_u8(vdup_n_u8(signs),vcreate_u8(0x8040201008040201ull));
            return vsub_u8(veor_u8(vcreate_u8(v),negative),negative);
        };
        auto a=vcombine_u8(cell(0),cell(1)),b=vcombine_u8(cell(2),cell(3));
        float d=readHalf(p);
        if constexpr(type==IQ2_XS || type==IQ2_S) {
            byte scales=p[(type==IQ2_XS?66:74)+g];
            add(a,b,d*.125f,0,2*(scales&15)+1,2*(scales>>4)+1);
        } else if constexpr(type==IQ3_XXS) add(a,b,d*(.25f+.5f*(flags>>28)));
        else add(a,b,d*(1+2*((p[106+g/2]>>(4*(g%2)))&15)));
        if(g==7) p+=type==IQ2_XS?74:type==IQ2_S?82:type==IQ3_XXS?98:110;
    } else if constexpr(type==IQ1_S || type==IQ2_XXS) {
        const int g=j&7;
        uint64_t cells[4];
        float factor,offset=0;
        if constexpr(type==IQ1_S) {
            const uint32_t flags=p[34+g*2]|(p[35+g*2]<<8);
            const byte *low=p+2+g*4;
            for(int a=0;a<4;a++)
                cells[a]=iq::iq1s_grid[low[a]+((flags>>(a*3)&7)<<8)];
            factor=readHalf(p)*(2*((flags>>12)&7)+1);
            offset=(flags&0x8000u)?-0.125f:0.125f;
        } else {
            auto group=p+2+8*g;
            uint32_t flags;__builtin_memcpy(&flags,group+4,4);
            factor=readHalf(p)*(.125f+.25f*(flags>>28));
            for(int a=0;a<4;a++) {
                uint64_t v=iq::iq2xxs_grid[group[a]];
                byte signs=iq::ksigns_iq2xs[(flags>>(a*7))&127];
                // Expand the sign bitmap and negate the selected lanes.
                const auto bits=vand_u8(vdup_n_u8(signs),vcreate_u8(0x8040201008040201ull));
                auto flip=vcgt_u8(bits,vdup_n_u8(0));
                auto res=vsub_u8(veor_u8(vcreate_u8(v),flip),flip);
                cells[a]=vget_lane_u64(vreinterpret_u64_u8(res),0);
            }
        }
        const auto q=vreinterpretq_u8_u64(vld1q_u64(cells));
        const auto u=vreinterpretq_u8_u64(vld1q_u64(cells+2));
        add(q,u,factor,offset);
        if(g==7) p+=(type==IQ1_S?50:66);
    } else if constexpr(type==Q4_K || type==Q5_K) {
        int g=j&7;
        const byte *s=p+4,*q=p+(type==Q4_K?16:48)+32*(g>>1);
        int a=g<4?(s[g]&63):((s[g+4]&15)|((s[g-4]>>6)<<4));
        int m=g<4?(s[g+4]&63):((s[g+4]>>4)|((s[g]>>6)<<4));
        float scale=readHalf(p)*a,bias=readHalf(p+2)*m;
        auto v0=vld1q_u8(q),v1=vld1q_u8(q+16);
        if(g&1) {v0=vshrq_n_u8(v0,4); v1=vshrq_n_u8(v1,4);}
        else {v0=vandq_u8(v0,mask); v1=vandq_u8(v1,mask);}
        if constexpr(type==Q5_K) {
            auto shift=vdupq_n_s8(4-g);
            v0=vorrq_u8(v0,vandq_u8(vshlq_u8(vld1q_u8(p+16),shift),vdupq_n_u8(16)));
            v1=vorrq_u8(v1,vandq_u8(vshlq_u8(vld1q_u8(p+32),shift),vdupq_n_u8(16)));
        }
        add(v0,v1,scale,bias);
        if(g==7) p+=(type==Q4_K?144:176);
    } else {
        static_assert(type==Q6_K);
        int g=j&7;
        const byte *low=p+(g/4)*64+(g&1)*32,*high=p+128+(g/4)*32;
        auto shift=vdupq_n_s8(int8_t(4-(g&3)*2));
        auto decode=[&](int i) {
            auto lo=vld1q_u8(low+i);
            lo=(g&2)?vshrq_n_u8(lo,4):vandq_u8(lo,mask);
            auto hi=vandq_u8(vshlq_u8(vld1q_u8(high+i),shift),vdupq_n_u8(48));
            return vsubq_u8(vorrq_u8(lo,hi),vdupq_n_u8(32));
        };
        auto a=decode(0),c=decode(16);
        const float s=readHalf(p+208);
        const int sa=int8_t(p[192+2*g]),sb=int8_t(p[193+2*g]);
        add(a,c,s,0,sa,sb);
        if(g==7) p+=210;
    }
    return result;
}

template<int type>
inline float32x4_t accumulate(float32x4_t acc,const Quad &q,int32x4_t value,
                              float scale,float bias) {
    auto y=vcvtq_f32_s32(value);
    auto factor=vld1q_f32(q.scale);
    if constexpr(affineScale<type>) {
        auto offset=vmulq_n_f32(vcvtq_f32_s32(vld1q_s32(q.sum)),bias);
        y=vfmaq_n_f32(vnegq_f32(offset),y,scale);
    } else {
        if constexpr(type==IQ1_S) y=vfmaq_n_f32(y,vcvtq_f32_s32(vld1q_s32(q.sum)),bias);
        factor=vmulq_n_f32(factor,scale);
    }
    return vfmaq_f32(acc,factor,y);
}
} // namespace stella::qblock
#endif
