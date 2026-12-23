#include "math.h"
#include "third_party/iq_tables.h"
#include "third_party/iq_more.h"
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace stella {
namespace {
template<class T> T load(const byte *p) {
    T v;
    std::memcpy(&v,p,sizeof v);
    return v;
}
template<class T> void convert(const byte *p,int n,float *dst) {
    for(int j=0;j<n;j++) dst[j]=float(load<T>(p+j*sizeof(T)));
}
float magnitude(byte q) {
    int e=(q>>3)&15, m=q&7;
    return e ? std::ldexp(float(8+m),e-10) : float(m)*(1.f/512.f);
}
inline int nibble(const byte *q,int n) {return (q[n/2]>>((n%2)*4))&15;}

template<int type> void classic(const byte *p,float *dst,int n) {
    constexpr bool extra=type==Q5_0 || type==Q5_1;
    constexpr bool affine=type==Q4_1 || type==Q5_1;
    constexpr bool fp4=type==MXFP4;
    constexpr int bytes=16+(fp4?1:affine?4:2)+(extra?4:0);
    for(int i=0;i<n;i+=32,p+=bytes) {
        const float scale=fp4?std::ldexp(1.f,int(*p)-128):readHalf(p);
        const float bias=affine?readHalf(p+2):0;
        const uint32_t hi=extra?load<uint32_t>(p+bytes-20):0;
        auto qs=p+bytes-16;
        for(int j=0;j<32;j++) {
            int q=((qs[j%16]>>(4*(j/16)))&15)+int((hi>>j)&1)*16;
            if constexpr(type==IQ4_NL) q=iq::kvalues_iq4nl[q];
            else if constexpr(fp4) q=iq::kvalues_fp4[q];
            else if constexpr(!affine) q-=extra?16:8;
            dst[i+j]=scale*q+bias;
        }
    }
}
template<int type> void indexed(const byte *p,float *dst,int n) {
    constexpr int bytes=type==IQ2_XS?74:type==IQ2_S?82:type==IQ3_XXS?98:110;
    for(int i=0;i<n;i+=256,p+=bytes) {
        const float d=readHalf(p);
        for(int g=0;g<8;g++) {
            const uint32_t packed=type==IQ3_XXS?load<uint32_t>(p+66+4*g):0;
            for(int j=0;j<4;j++) {
                const int k=4*g+j;
                uint64_t grid;
                int signs;
                float s;
                if constexpr(type==IQ2_XS) {
                    auto bits=load<uint16_t>(p+2+2*k);
                    signs=iq::ksigns_iq2xs[bits>>9];
                    grid=iq::iq2xs_grid[bits&511];
                    s=d*(2*nibble(p+66,k/2)+1)*.125f;
                } else if constexpr(type==IQ2_S) {
                    signs=p[34+k];
                    grid=iq::iq2s_grid[p[2+k]+256*((p[66+g]>>(2*j))&3)];
                    s=d*(2*nibble(p+74,k/2)+1)*.125f;
                } else if constexpr(type==IQ3_XXS) {
                    signs=iq::ksigns_iq2xs[(packed>>(7*j))&127];
                    grid=iq::iq3xxs_grid[p[2+2*k]]|(uint64_t(iq::iq3xxs_grid[p[3+2*k]])<<32);
                    s=d*(2*(packed>>28)+1)*.25f;
                } else {
                    // IQ3_S has two independent nine-bit grid indices per sign byte.
                    int hi=p[66+g]>>(2*j);
                    signs=p[74+k];
                    grid=iq::iq3s_grid[p[2+2*k]+256*(hi&1)]|
                         (uint64_t(iq::iq3s_grid[p[3+2*k]+128*(hi&2)])<<32);
                    s=d*(2*nibble(p+106,g)+1);
                }
                for(int a=0;a<8;a++)
                    dst[i+8*k+a]=s*int(byte(grid>>(8*a)))*((signs>>a)&1?-1:1);
            }
        }
    }
}
template<int count> void ternary(const byte *p,float *dst,int n) {
    constexpr int tail=count/64,body=(count-tail*4)/5;
    for(int i=0;i<n;i+=count,p+=body+tail+2) {
        const float d=readHalf(p+body+tail);
        int pos=0;
        auto chunk=[&](int width,int digits) {
            int mul=1;
            for(int a=0;a<digits;a++,mul*=3)
                for(int k=0;k<width;k++) *dst++=d*((byte(p[pos+k]*mul)*3>>8)-1);
            pos+=width;
        };
        for(int width:{32,16,8}) while(pos+width<=body) chunk(width,5);
        chunk(tail,4);
    }
}
} // namespace

// Portable dequantization also serves as a separate reference for the dot kernels.
void unpack(const Tensor &t,int row,float *dst) {
    auto p=t.data+t.stride*row;
    if(t.type==F32) {__builtin_memcpy(dst,p,t.stride);return;}
    if(t.type==F16 || t.type==BF16) {
        for(int j=0;j<t.cols;j++) {
            uint16_t raw; __builtin_memcpy(&raw,p+2*j,2);
            dst[j]=(t.type==F16)?halfFloat(raw):std::bit_cast<float>(uint32_t(raw)<<16);
        }
        return;
    }
    switch(t.type) {
        case I8: return convert<int8_t>(p,t.cols,dst);
        case I16: return convert<int16_t>(p,t.cols,dst);
        case I32: return convert<int32_t>(p,t.cols,dst);
        case I64: return convert<int64_t>(p,t.cols,dst);
        case F64: return convert<double>(p,t.cols,dst);
        case F8_E4M3:
            for(int j=0;j<t.cols;j++) {
                byte q=p[j];
                dst[j]=(q&127)==127?NAN:(q&128?-1.f:1.f)*magnitude(q);
            }
            return;
        case Q4_0: return classic<Q4_0>(p,dst,t.cols);
        case Q4_1: return classic<Q4_1>(p,dst,t.cols);
        case Q5_0: return classic<Q5_0>(p,dst,t.cols);
        case Q5_1: return classic<Q5_1>(p,dst,t.cols);
        case IQ4_NL: return classic<IQ4_NL>(p,dst,t.cols);
        case MXFP4: return classic<MXFP4>(p,dst,t.cols);
        case NVFP4:
            for(int i=0;i<t.cols;i+=64,p+=36)
                for(int g=0;g<4;g++) {
                    const float d=p[g]==127?0:magnitude(p[g])*.5f;
                    for(int j=0;j<16;j++) {
                        int q=(p[4+g*8+j%8]>>(4*(j/8)))&15;
                        dst[i+16*g+j]=d*iq::kvalues_fp4[q];
                    }
                }
            return;
        case IQ2_XS: return indexed<IQ2_XS>(p,dst,t.cols);
        case IQ2_S: return indexed<IQ2_S>(p,dst,t.cols);
        case IQ3_XXS: return indexed<IQ3_XXS>(p,dst,t.cols);
        case IQ3_S: return indexed<IQ3_S>(p,dst,t.cols);
        case Q8_0: case Q8_1:
            for(int i=0;i<t.cols;i+=32,p+=t.type==Q8_0?34:36) {
                float d=readHalf(p);
                auto qs=p+(t.type==Q8_0?2:4);
                for(int j=0;j<32;j++) dst[i+j]=d*int8_t(qs[j]);
            }
            return;
        case Q1_0: case Q2_0: {
            int bits=t.type==Q1_0?1:2;
            int width=128/bits;
            for(int i=0;i<t.cols;i+=width,p+=18) {
                float d=readHalf(p);
                for(int j=0;j<width;j++) {
                    int q=p[2+j*bits/8]>>((j*bits)%8);
                    dst[i+j]=d*(bits==1?2*(q&1)-1:(q&3)-1);
                }
            }
            return;
        }
        case PTQ1_0: return ternary<128>(p,dst,t.cols);
        case TQ1_0: return ternary<256>(p,dst,t.cols);
    }
    for(int i=0;i<t.cols;i+=256) {
        if(t.type==IQ1_M) {
            uint16_t h=0;
            for(int j=0;j<4;j++) h|=(p[49+2*j]>>4)<<(4*j);
            const float d=halfFloat(h);
            for(int k=0;k<32;k++) {
                const int shift=3*((k/2)%4);
                const int scale=(load<uint16_t>(p+48+2*(k/8))>>shift)&7;
                const int flags=nibble(p+32,k);
                const auto grid=iq::iq1s_grid[p[k]+256*(flags&7)];
                for(int j=0;j<8;j++)
                    dst[i+k*8+j]=d*(2*scale+1)*(int8_t(grid>>(8*j))+((flags&8)?-.125f:.125f));
            }
            p+=56;
        } else if(t.type==IQ4_XS) {
            const float d=readHalf(p);
            const int upper=load<uint16_t>(p+2);
            for(int k=0;k<8;k++) {
                float s=d*(nibble(p+4,k)+16*((upper>>(2*k))&3)-32);
                for(int j=0;j<32;j++) {
                    int q=(p[8+k*16+j%16]>>(4*(j/16)))&15;
                    dst[i+k*32+j]=s*iq::kvalues_iq4nl[q];
                }
            }
            p+=136;
        } else if(t.type==Q8_K) {
            float d=load<float>(p);
            for(int j=0;j<256;j++) dst[i+j]=d*int8_t(p[4+j]);
            p+=292;
        } else if(t.type==TQ2_0 || t.type==Q2_K || t.type==Q3_K) {
            auto qs=p+(t.type==Q2_K?16:t.type==Q3_K?32:0);
            const float s=readHalf(p+(t.type==Q2_K?80:t.type==Q3_K?108:64));
            for(int g=0;g<16;g++) {
                const int lo=t.type==Q3_K?(p[96+g%8]>>(g/8*4))&15:0; // Q3_K scale low bits
                const int hi=t.type==Q3_K?(p[104+g%4]>>(2*(g/4)))&3:0;
                const int scale=t.type==Q3_K?lo+16*hi-32:t.type==Q2_K?p[g]&15:1;
                const float bias=t.type==Q2_K?readHalf(p+82)*(p[g]>>4):0;
                for(int j=0;j<16;j++) {
                    int idx=(g%2)*16+j;
                    int q=(qs[g/8*32+idx]>>((g/2)%4*2))&3;
                    if(t.type==Q3_K && !(p[idx]&(1<<(g/2)))) q-=4;
                    if(t.type==TQ2_0) q--;
                    dst[i+g*16+j]=s*scale*q-bias;
                }
            }
            p+=t.type==Q2_K?84:t.type==Q3_K?110:66;
        } else if(t.type==IQ1_S) {
            const float factor=readHalf(p);
            for(int g=0;g<8;g++) {
                auto flags=p[34+2*g]+(p[35+2*g]<<8);
                float scale=factor*(1+2*((flags>>12)&7));
                float offset=(flags&32768)?-0.125f:0.125f;
                for(int j=0;j<4;j++) {
                    int code=p[2+4*g+j]+256*((flags>>(3*j))&7);
                    uint64_t vector=iq::iq1s_grid[code];
                    for(int n=0;n<8;n++) dst[i+g*32+8*j+n]=scale*(int8_t(vector>>(8*n))+offset);
                }
            }
            p+=50;
        } else if(t.type==IQ2_XXS) {
            const float factor=readHalf(p);
            for(int g=0;g<8;g++) {
                auto block=p+2+8*g;
                uint32_t flags;std::memcpy(&flags,block+4,4);
                float scale=factor*((flags>>28)*.25f+.125f);
                for(int j=0;j<4;j++) {
                    uint64_t vector=iq::iq2xxs_grid[block[j]];
                    int signs=iq::ksigns_iq2xs[(flags>>(7*j))&127];
                    for(int n=0;n<8;n++)
                        dst[i+g*32+8*j+n]=scale*int(byte(vector>>(8*n)))*((signs&(1<<n))?-1:1);
                }
            }
            p+=66;
        } else if(t.type==Q6_K) {
            float s=readHalf(p+208);
            for(int j=0;j<256;j++) {
                int bank=j/128,index=j%128;
                int low=(p[bank*64+index%64]>>(index/64*4))&15;
                int high=(p[128+bank*32+index%32]>>(index/32*2))&3;
                dst[i+j]=s*int8_t(p[192+j/16])*(low+16*high-32);
            }
            p+=210;
        } else if(t.type==Q4_K || t.type==Q5_K) {
            const byte *meta=p+4,*bits=p+(t.type==Q4_K?16:48);
            for(int g=0;g<8;g++) {
                int a=g<4?meta[g]&63:(meta[g+4]&15)+((meta[g-4]>>6)<<4);
                int b=g<4?meta[g+4]&63:(meta[g+4]>>4)+((meta[g]>>6)<<4);
                float d=readHalf(p)*a,m=readHalf(p+2)*b;
                for(int j=0;j<32;j++) {
                    int q=(bits[(g/2)*32+j]>>(4*(g%2)))&15;
                    if(t.type==Q5_K) q|=((p[16+j]>>g)&1)<<4;
                    dst[i+32*g+j]=q*d-m;
                }
            }
            p+=t.type==Q4_K?144:176;
        } else throw std::runtime_error("未实现的权重解码");
    }
}
} // namespace stella
