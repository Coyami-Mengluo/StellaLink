// Android experiment: actual normalized token embeddings -> first Q projection.
// Both paths keep the original per-block GGUF scales and per-32-value int8 activations.
#include "graph.h"
#include "math.h"
#include "token.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

using namespace stella;
namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return v[v.size()/2];
}
std::vector<int> input(Tokenizer &t,int n) {
    std::string text;
    std::vector<int> ends;
    auto add=[&](const std::string &s){text+=s;ends.push_back(int(text.size()));};
    ends.push_back(-1);add("user");add("\n");
    while(text.size()<size_t(n*8)) {
        add("请用中文解释为什么在月球上看不到蓝色的天空");add("。");
        add("从自然科学出发");add("，");add("介绍光的散射与大气组成之间的联系");add("。");
    }
    auto ids=t.encode({reinterpret_cast<const byte*>(text.data()),text.size()},ends);
    check(ids.size()>=size_t(n),"short prompt");
    ids.resize(n);
    return ids;
}
struct Factors {float scale,bias;};
struct Trial {
    int m,k,n,groups;
    vk::Graph graph;
    Math &math;
    Math baseline{6,false,false};
    Tensor q;
    Floats x,cpu,gpu;
    std::vector<Act> activations;
    std::vector<Factors> factors;
    double dispatch=0;
    Trial(int rows,Weights &model,Math &math,Tokenizer &tokenizer)
          :m(rows),k(model.dim),n(model.qDim()),groups(k/32),math(math),q(model.blocks[0].q),
           x(m*k),cpu(m*n),gpu(m*n),activations(m*groups),factors(n*groups) {
        check(q.type==Q4_K || q.type==Q8_0,"use Q4_K or Q8_0 first Q projection");
        auto ids=input(tokenizer,m);
        for(int i=0;i<m;i++) {
            auto v=x.data()+i*k;
            unpack(model.embed,ids[i],v);
            rms(v,model.blocks[0].attNorm.fp(),v,k,model.epsilon);
        }
        auto start=Clock::now();
        graph.open(m,32,n,false,true,false,640ull<<20,true,groups);
        auto b=static_cast<int8_t*>(graph.mapped(1));
        double create=ms(start);
        start=Clock::now();
        math.pool.parallel(groups,[&](int begin,int end){
            for(int g=begin;g<end;g++) for(int r=0;r<n;r++) {
                auto row=q.data+q.stride*r;
                auto &f=factors[g*n+r];
                if(q.type==Q8_0) {
                    auto p=row+34*g;
                    f={readHalf(p),0};
                    for(int d=0;d<32;d++) b[(g*32+d)*n+r]=int8_t(p[d+2]);
                } else {
                    int i=g%8;
                    auto p=row+144*(g/8);
                    auto meta=p+4;
                    auto codes=p+16+32*(i/2);
                    int sc=i<4?meta[i]&63:(meta[i+4]&15)+((meta[i-4]>>6)<<4);
                    int mi=i<4?meta[i+4]&63:(meta[i+4]>>4)+((meta[i]>>6)<<4);
                    f={readHalf(p)*sc,readHalf(p+2)*mi};
                    for(int d=0;d<32;d++) b[(g*32+d)*n+r]=int8_t((codes[d]>>(4*(i%2)))&15);
                }
            }
        });
        printf("first q GGUF=%u M=%d K=%d N=%d graph=%.2fMiB metadata=%.2fMiB open=%.3fms pack=%.3fms\n",
               q.type,m,k,n,graph.bytes()/1048576.,factors.size()*sizeof(Factors)/1048576.,create,ms(start));
    }
    double arm(bool old=false) {
        auto start=Clock::now();
        auto &backend=old?baseline:math;
        for(int i=0;i<m;i+=16) backend.linear(q,x.data()+i*k,cpu.data()+i*n,std::min(m-i,16));
        return ms(start);
    }
    double accelerator() {
        auto start=Clock::now();
        quantize32(x.data(),activations.data(),groups*m);
        auto a=static_cast<int8_t*>(graph.mapped(0));
        for(int g=0;g<groups;g++) for(int i=0;i<m;i++)
            std::memcpy(a+(g*m+i)*32,activations[i*groups+g].quant,32);
        auto before=Clock::now();
        graph.submit();
        dispatch=ms(before);
        auto c=static_cast<const int32_t*>(graph.mapped(2));
        math.pool.parallel(m,[&](int begin,int end){
            for(int i=begin;i<end;i++) {
                auto row=gpu.data()+i*n;
                std::fill_n(row,n,0);
                for(int g=0;g<groups;g++) {
                    const auto &act=activations[i*groups+g];
                    auto dot=c+(g*m+i)*n;
                    auto meta=factors.data()+g*n;
                    for(int j=0;j<n;j++)
                        row[j]+=act.scale*(meta[j].scale*dot[j]-meta[j].bias*act.sum);
                }
            }
        });
        return ms(start);
    }
    double checkAll() {
        double err=0,norm=0;
        for(size_t i=0;i<cpu.size();i++) {
            double delta=cpu[i]-gpu[i];
            err+=delta*delta;
            norm+=double(cpu[i])*cpu[i];
        }
        double relative=std::sqrt(err/norm);
        check(relative<5e-5,"CPU/graph mismatch");
        return relative;
    }
    void compare() {
        auto firstCpu=arm(),firstGpu=accelerator();
        printf("cold CPU=%.4fms graph=%.4fms relative_l2=%.6g\n",firstCpu,firstGpu,checkAll());
        std::vector<double> host,old,device,submits;
        arm(true);
        checkAll();
        for(int i=0;i<13;i++) {
            if(i%2) {host.push_back(arm());old.push_back(arm(true));}
            device.push_back(accelerator());
            submits.push_back(dispatch);
            if(!(i%2)) {old.push_back(arm(true));host.push_back(arm());}
        }
        arm();
        printf("M=%d original_cpu=%.4fms packed_cpu=%.4fms speedup=%.3f\n",m,median(old),median(host),median(old)/median(host));
        printf("M=%d median CPU=%.4fms Graph_dispatch=%.4fms Graph_total=%.4fms speedup=%.3f relative_l2=%.6g outputs=%zu\n",
               m,median(host),median(submits),median(device),median(host)/median(device),checkAll(),gpu.size());
    }
};
}
int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        check(argc>=2,"usage: stella-prefill QWEN.gguf [M]");
        int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
        check(fd>=0,"failed to open Qwen");
        Weights w(fd,true);
        close(fd);
        Tokenizer t(std::move(w.vocab));
        Math math(6);
        if(argc>2) {
            int m=std::stoi(argv[2]);check(m>=1 && m<=128,"invalid batch");
            Trial(m,w,math,t).compare();
        } else {
            for(int m:{1,16,64,128}) Trial(m,w,math,t).compare();
        }
        struct rusage mem{};getrusage(RUSAGE_SELF,&mem);
        printf("PASS peak=%.1fMiB\n",mem.ru_maxrss/1024.);
        return 0;
    } catch(const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
