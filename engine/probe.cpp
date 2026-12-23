#include "device.h"
#include "gguf.h"
#include "math.h"
#include "token.h"
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <cmath>
#include <random>
#include <algorithm>

using namespace stella;

int main(int argc,char **argv) {
    try {
        puts(devices().c_str());
        for(int m=1;m<argc;m++) {
            int fd=open(argv[m],O_RDONLY|O_CLOEXEC);
            check(fd>=0,"open failed");
            Weights w(fd,true); close(fd);
            printf("%s: %d layers, %d/%d experts, %zu static bytes, %zu bytes per expert max\n",
                   w.name.c_str(),w.layers,w.used,w.experts,w.always,w.maxExpert);
            printf("output type=%u size=%dx%d bytes=%zu\n",w.output.type,w.output.rows,w.output.cols,w.output.bytes());
            Tokenizer tok(std::move(w.vocab));
            std::string text="你好世界";
            std::vector<int> ends={-1,int(text.size()),-2};
            auto ids=tok.encode(Bytes(reinterpret_cast<const byte*>(text.data()),text.size()),ends);
            std::string decoded;
            for(int i:ids){printf("%d ",i);decoded+=tok.decode(i);}
            puts(decoded.c_str());
            check(decoded=="<|im_start|>"+text+"<|im_end|>","BPE round trip");
            Math ref(3,true), fast(4);
            std::mt19937 rng(1405);
            auto &l=w.blocks[0];
            for(auto t:{l.q,l.down,l.out,w.embed}) {
                t.rows=std::min(t.rows,256);
                Floats x(t.cols*3), a(t.rows*3), b(a.size());
                for(auto &f:x) f=int(rng()%255)-127;
                for(size_t i=0;i<x.size();i+=32) x[i]=127; // exactly representable by activation packing
                ref.linear(t,x.data(),a.data(),3);
                fast.linear(t,x.data(),b.data(),3);
                float err=0,peak=0;
                for(size_t j=0;j<a.size();j++) {
                    check(std::isfinite(b[j]),"nonfinite kernel output");
                    peak=std::max(peak,std::abs(a[j])); err=std::max(err,std::abs(a[j]-b[j]));
                }
                printf("type=%d fast=%d err=%g peak=%g\n",t.type,fast.fast(),err,peak);
                check(err<0.0001f*std::max(1.f,peak),"kernel mismatch");
            }
        }
    } catch (const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
