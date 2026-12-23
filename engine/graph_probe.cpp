#include "graph.h"
#include "math.h"
#include <cstdio>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <random>

using namespace stella;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}

int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        auto arg=[&](int i,int def){return argc>i?std::atoi(argv[i]):def;};
        int m=arg(1,16),k=arg(2,64),n=arg(3,128);
        bool half=arg(4,1),wide=arg(5,1),stats=arg(6,0),integer=arg(7,0);
        check(m>=1&&m<=128&&k>=16&&k<=16384&&n>=16&&n<=160000,"invalid shape");
        printf("Graph MATMUL %dx%dx%d %s -> %s stats=%d\n",m,k,n,integer?"i8":half?"f16":"f32",
            integer?"i32":(wide||!half)?"f32":"f16",stats);
        auto start=Clock::now();
        vk::Graph g;
        g.open(m,k,n,half,wide,stats,896ull<<20,integer);
        printf("allocation %zu bytes, ready %.3f ms, stats enabled=%d buffer %llu\n",g.bytes(),ms(start),g.statsEnabled(),
            (unsigned long long)g.statsBytes());
        std::mt19937 rand(876);
        for(int t=0;t<2;t++) {
            size_t size=t==0?size_t(m)*k:size_t(k)*n;
            auto a=g.mapped(t);
            for(size_t i=0;i<size;i++) {
                float v=(int(rand()%15)-7)/32.f;
                if(integer) static_cast<int8_t*>(a)[i]=int(rand()%31)-15;
                else if(half) static_cast<Half*>(a)[i]=asHalf(v);
                else static_cast<float*>(a)[i]=v;
            }
        }
        auto read=[&](int t,size_t i){
            auto a=g.mapped(t);
            if(integer) return float(t==2?static_cast<int32_t*>(a)[i]:static_cast<int8_t*>(a)[i]);
            return half && !(wide && t==2)?halfFloat(static_cast<Half*>(a)[i]):static_cast<float*>(a)[i];
        };
        auto verify=[&] {
            float err=0,peak=0;
            for(int i=0;i<m;i++) for(int j=0;j<n;j+=std::max(1,n/128)) {
                float ref=0;
                for(int p=0;p<k;p++) ref+=read(0,i*k+p)*read(1,size_t(p)*n+j);
                float out=read(2,i*n+j);
                check(std::isfinite(out),"nonfinite result");
                peak=std::max(peak,std::abs(ref));
                err=std::max(err,std::abs(ref-out));
            }
            printf("max_error=%.8f peak=%f first=%f stats_nonzero=%zu\n",err,peak,read(2,0),g.activeStatsBytes());
            check(integer?err==0:err<std::max(0.001f,peak*0.001f),"answer mismatch");
        };
        start=Clock::now();g.submit();printf("dispatch %.3f ms\n",ms(start));verify();
        memset(g.mapped(0),0,k*(integer?1:(half?2:4)));
        start=Clock::now();
        for(int i=0;i<10;i++) g.submit();
        printf("average %.3f ms\n",ms(start)/10);verify();
        puts("OK");
    }catch(const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
