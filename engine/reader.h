#pragma once
#include "gguf.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace stella {
struct ShortIndex : std::runtime_error {
    ShortIndex():std::runtime_error("模型头截断或超过 128 MiB") {}
};
class Reader {
    const byte *at, *end;
public:
    explicit Reader(const Mapped &file):at(file.base),end(file.base+std::min<size_t>(file.mappedSize,128ull<<20)){}
    const byte *take(size_t n) {
        if(n>size_t(end-at)) throw ShortIndex();
        auto p=at; at+=n; return p;
    }
    template<class T> T num() {
        T x; memcpy(&x,take(sizeof(T)),sizeof(T)); return x;
    }
    std::string str(size_t cap=1048576) {
        auto n=num<uint64_t>();
        check(n<=cap,"GGUF 字符串长度越界");
        return std::string(reinterpret_cast<const char*>(take(n)),n);
    }
    size_t offset(const Mapped &f) const {return at-f.base;}
    double scalar(uint32_t t) {
        switch(t) {
            case 0: case 7: return num<uint8_t>();
            case 1: return num<int8_t>();
            case 2: return num<uint16_t>();
            case 3: return num<int16_t>();
            case 4: return num<uint32_t>();
            case 5: return num<int32_t>();
            case 6: return num<float>();
            case 10: return double(num<uint64_t>());
            case 11: return double(num<int64_t>());
            case 12: return num<double>();
            default: throw std::runtime_error("GGUF 元数据类型无效");
        }
    }
    void skipArray(uint32_t t, size_t n) {
        if(t==8) {
            for(size_t i=0;i<n;i++) take(num<uint64_t>());
            return;
        }
        static const int widths[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
        check(t<std::size(widths) && widths[t]>0,"不支持嵌套元数据");
        take(n*widths[t]);
    }
};
}
