#include "project.h"
#include "graph.h"
#include <bit>
#include <cmath>
#include <cstdio>

namespace stella {
namespace {
using namespace vk;

struct Block {
    uint32_t words[8];
    uint32_t meta;
};
static_assert(sizeof(Block)==36);
Block extract(const Tensor &w,int row,int j) {
    const byte *base=w.data+w.stride*row;
    Block b{};
    if(w.type==Q8_0) {
        const byte *p=base+34*j;
        std::memcpy(&b.meta,p,2);
        b.meta|=0x01010000u;
        std::memcpy(b.words,p+2,32);
    } else {
        const byte *p=base+210*(j/8);
        int g=j%8;
        std::memcpy(&b.meta,p+208,2);
        b.meta|=(uint32_t(p[192+2*g])<<16)|(uint32_t(p[193+2*g])<<24);
        const byte *low=p+(g/4)*64+32*(g%2),*high=p+128+(g/4)*32;
        auto out=reinterpret_cast<int8_t*>(b.words);
        for(int i=0;i<32;i++) {
            int a=(low[i]>>(g&2?4:0))&15;
            int h=(high[i]>>(2*(g%4)))&3;
            out[i]=int8_t(a+16*h-32);
        }
    }
    return b;
}

// Group columns by output row tiles. Both paths preserve the GGUF 16/32-wide
// scales; an entire row is never approximated with a single quantization scale.
constexpr int Tile=256;
template<class Flush> void pack(const Tensor &w,Math &math,Flush flush) {
    const int groups=w.cols/32;
    math.pool.parallel((w.rows+Tile-1)/Tile,[&](int begin,int end) {
        std::vector<Block> tile(Tile*groups);
        for(int t=begin;t<end;t++) {
            int row=t*Tile,len=std::min(w.rows-row,Tile);
            for(int r=0;r<len;r++) for(int j=0;j<groups;j++) tile[j*Tile+r]=extract(w,row+r,j);
            for(int j=0;j<groups;j++) flush(tile.data()+j*Tile,row,len,j);
        }
    });
}

class TensorProduct final: public Projection {
    Graph graph;
    std::vector<uint32_t> meta;
    int rows=0,groups=0,parts=0;
    Pool *pool=nullptr;
public:
    void prepare(const Tensor &w,Math &math,uint64_t max) {
        rows=w.rows;groups=w.cols/32;parts=w.type==Q8_0?1:2;pool=&math.pool;
        meta.resize(size_t(rows)*groups);
        graph.open(1,32/parts,rows,false,true,false,max-meta.size()*4,true,groups*parts);
        auto weights=static_cast<byte*>(graph.mapped(1));
        pack(w,math,[&](const Block *b,int offset,int len,int j) {
            for(int r=0;r<len;r++) meta[j*rows+offset+r]=b[r].meta;
            for(int q=0;q<32;q++) {
                auto dst=weights+(j*32+q)*rows+offset;
                for(int r=0;r<len;r++) dst[r]=reinterpret_cast<const byte*>(b[r].words)[q];
            }
        });
    }
    void run(std::span<const Act> x,float *out) override {
        auto input=static_cast<byte*>(graph.mapped(0));
        for(int j=0;j<groups;j++) std::memcpy(input+j*32,x[j].quant,32);
        graph.submit();
        auto y=static_cast<const int32_t*>(graph.mapped(2));
        pool->parallel(rows,[&](int b,int e){
            std::fill(out+b,out+e,0);
            for(int j=0;j<groups;j++) {
                auto a=y+j*parts*rows;
                for(int i=b;i<e;i++) {
                    uint32_t m=meta[j*rows+i];
                    int z=parts==1?a[i]:a[i]*int8_t(m>>16)+a[rows+i]*int8_t(m>>24);
                    out[i]+=halfFloat(Half(m))*x[j].scale*z;
                }
            }
        });
    }
    uint64_t bytes() const override {return graph.bytes()+meta.size()*4;}
    std::string label() const override {return "ARM Graph INT8 输出层";}
};
}

uint64_t extraBudget(const Tensor &w,Offload backend) {
    if(backend==Offload::None) return 0;
    return (backend==Offload::Vulkan?w.bytes():uint64_t(w.rows)*(w.cols/32)*44)+(96ull<<20);
}

std::unique_ptr<Projection> Projection::make(const Tensor &w,Offload backend,Math &math) {
    check(w.cols%32==0 && (backend==Offload::Vulkan?denseMatrix(w):(w.type==Q8_0 || w.type==Q6_K)),
          "此权重格式不适用于所选输出层加速");
    auto budget=extraBudget(w,backend);
    check(budget<=(1024ull<<20),"GPU 工作区超过 1 GiB");
    // Check all rows with a non-uniform vector before permitting actual inference.
    Floats a(w.rows),b(w.rows),x(w.cols);
    for(int i=0;i<w.cols;i++) x[i]=float((i*97)%251-125)/128.f;
    std::vector<Act> q(w.cols/32);
    quantize32(x.data(),q.data(),int(q.size()));
    math.linear(w,x.data(),a.data(),1);
    auto validated=[&](std::unique_ptr<Projection> p) {
        p->run(q,b.data());
        for(int i=0;i<w.rows;i++)
            check(std::isfinite(a[i]) && std::isfinite(b[i]) && std::abs(a[i]-b[i])<=0.0005f*(1+std::abs(a[i])),
                  "输出层计算结果与 CPU 不一致");
        return p;
    };
    if(backend==Offload::Vulkan) {
        try {return validated(vulkanHead(w,budget,false));}
        catch(const std::exception &e) {
            std::string_view msg=e.what();
            if(msg.find("pipeline")==msg.npos && msg.find("shader module")==msg.npos &&
               msg.find("与 CPU 不一致")==msg.npos) throw;
            return validated(vulkanHead(w,budget,true));
        }
    }
    auto p=std::make_unique<TensorProduct>();
    p->prepare(w,math,budget);
    return validated(std::move(p));
}
}
