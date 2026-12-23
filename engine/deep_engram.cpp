#include "deep.h"
#include <algorithm>
#include <cmath>

namespace stella::deep {
void Runner::engram(const Block &b,std::span<State> xs,int pos) {
    check(w.table.file!=nullptr,"缺少 Engram 查找表");
    // The GGUF concatenates both layers' tables. head_offsets are already global.
    auto &multipliers=w.arrays.at("ple.layer_multipliers");
    auto &offsets=w.arrays.at("ple.head_offsets");
    auto &sizes=w.arrays.at("ple.head_vocab_sizes");
    auto &compressed=w.arrays.at("engram.token_map");
    const int n=int(xs.size()),e=b.engram;
    check(pos==int(prefix.size()),"Engram 历史长度错误");
    Floats bank(n*6144);
    Tensor row=w.table.tensor;
    check(row.stride==144,"Engram 类型不符");
    std::array<byte,144> packed{};
    row.rows=1;
    row.data=packed.data();
    for(int i=0;i<n;i++) {
        checkpoint();
        uint64_t rolling=0;
        for(int shift=0;shift<4;shift++) {
            int at=pos+i-shift;
            int id=at<0?2:at<pos?prefix[at]:xs[at-pos].token;
            check(id>=0 && id<V,"Engram 词元无效");
            rolling^=compressed[id]*multipliers[e*4+shift];
            if(shift==0) continue;
            for(int j=0;j<8;j++) {
                int slot=(shift-1)*8+j,col=e*24+slot;
                uint64_t index=offsets[col]+rolling%sizes[col];
                w.table.readAt(index*row.stride,row.stride,packed.data());
                unpack(row,0,bank.data()+(i*24+slot)*256);
            }
        }
    }
    Floats kv(n*D*(H+1));
    math.linear(b.lookup,bank.data(),kv.data(),n);
    for(int i=0;i<n;i++) {
        auto base=kv.data()+i*D*(H+1);
        auto value=base+H*D;
        for(int j=0;j<H;j++) {
            auto hidden=xs[i].h.data()+j*D;
            auto key=base+j*D;
            auto gate=b.lookupGate.fp()+j*D;
            float q[D];
            for(int d=0;d<D;d++) q[d]=hidden[d]*gate[d];
            float product=dot(q,key,D);
            float scale=1.f/std::sqrt(dot(hidden,hidden,D)/D+Eps);
            scale/=std::sqrt(dot(key,key,D)/D+Eps);
            product*=scale/std::sqrt(float(D));
            float logit=std::copysign(std::sqrt(std::max(1e-6f,std::abs(product))),product);
            float g=1.f/(1.f+std::exp(-logit));
            for(int d=0;d<D;d++) hidden[d]+=g*value[d];
        }
    }
}
}
