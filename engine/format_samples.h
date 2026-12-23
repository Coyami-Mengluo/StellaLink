#pragma once
#include "math.h"
#include <bit>
#include <cstring>

namespace stella::samples {
constexpr int cols=512,rows=64;
inline std::vector<byte> matrix(TypeInfo f) {
    std::vector<byte> raw(size_t(cols)*rows/f.width*f.bytes);
    uint32_t s=123456789u+f.id;
    for(auto &b:raw) {
        s=s*1664525u+1013904223u;
        b=byte(s>>24);
    }
    for(size_t offset=0;offset<raw.size();offset+=f.bytes) {
        auto p=raw.data()+offset;
        auto scale=[&](int i=0) {p[i+1]=0x20u|(p[i+1]&11u);};
        switch(f.id) {
            case F32: case Q8_K: p[3]=0x3cu|(p[3]&1u); break;
            case BF16: p[1]=0x3cu|(p[1]&1u);break;
            case F64: p[7]=0x3f;break;
            case Q4_1: case Q5_1: case Q4_K: case Q5_K: case Q8_1: scale();scale(2);break;
            case Q2_K: scale(80);scale(82);break;
            case Q3_K: scale(108);break;
            case Q6_K: scale(208);break;
            case IQ1_M: p[55]=(p[55]&15)|0x20;break;
            case TQ1_0: case PTQ1_0: case TQ2_0: scale(f.bytes-2);break;
            case MXFP4: *p=119+(*p&7);break;
            case NVFP4: for(int i=0;i<4;i++) p[i]&=127;break;
            case F8_E4M3: if((*p&127)==127) *p^=1;break;
            case I8: case I16: case I32: case I64: break;
            default: scale();
        }
    }
    return raw;
}
inline uint64_t digest(const Floats &values) {
    uint64_t h=14695981039346656037ull;
    for(float value:values) {
        h^=value==0?0:std::bit_cast<uint32_t>(value);
        h*=1099511628211ull;
    }
    return h;
}
}
