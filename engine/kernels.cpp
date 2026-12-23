// Device-only differential tests and paired timings. Timings include all
// activation packing, weight decoding, synchronization and FP32 rescaling.
#include "deep.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

using namespace stella;
namespace {
using Clock=std::chrono::steady_clock;
constexpr BatchKernel kernels[]={BatchKernel::Dot,BatchKernel::I8mm,BatchKernel::Sme2};
double compare(const Floats &x,const Floats &y,const char *kind,int batch,int rows) {
    double mass=0,diff=0;
    for(size_t i=0;i<x.size();i++) {
        const double d=double(x[i])-y[i];
        mass+=double(x[i])*x[i];
        diff+=d*d;
    }
    auto rel=std::sqrt(diff/std::max(mass,1e-30));
    if(!(rel<=1e-5)) {
        printf("%s batch=%d rows=%d relative_l2=%.8g\n",kind,batch,rows,rel);
        for(size_t i=0;i<x.size();i++) if(std::abs(x[i]-y[i])>1e-5*std::abs(x[i])) {
            printf("first difference at %zu ref=%.8g actual=%.8g\n",i,x[i],y[i]);break;
        }
        check(false,"kernel mismatch");
    }
    return rel;
}
Floats input(int cols,int batch,bool integer) {
    Floats x(cols*batch);
    for(int i=0;i<cols*batch;i++) {
        float v=integer?float(i%32?(i*59+(i/32)*31+13)%255-127:127)
                       :std::sin(i*.00073f)+std::cos(i*.47892f);
        x[i]=((i/32)%41==0)?0:v;
    }
    return x;
}
struct Test {
    Math dot,i8,sme;
    Math *fast[3]={&dot,&i8,&sme};
    int checked=0;
    double maxError=0;
    explicit Test(int n):dot(n,false,true,kernels[0]),i8(n,false,true,kernels[1]),sme(n,false,true,kernels[2]){}
    void checkOne(Tensor t,int batch,bool integer) {
        auto x=input(t.cols,batch,integer);
        Floats ref(batch*t.rows),y(ref.size());
        if(integer) Math(1,true).linear(t,x.data(),ref.data(),batch);
        else dot.linear(t,x.data(),ref.data(),batch);
        for(int i=integer?0:1;i<3;i++) {
            auto &m=*fast[i];
            auto ni=m.i8mmCalls,ns=m.smeCalls+m.smeFallbacks;
            m.linear(t,x.data(),y.data(),batch);
            check((m.i8mmCalls>ni)==(i==1 && batch>=2 && t.rows%2==0 && hasI8mm()),"I8MM dispatch");
            check((m.smeCalls+m.smeFallbacks>ns)==(i==2 && batch>=4 && t.rows%16==0 && hasSme2()),"SME2 dispatch");
            maxError=std::max(maxError,compare(ref,y,kernelName(m.choose(t,batch)),batch,t.rows));
            checked++;
        }
    }
    void stress(Tensor t,int n,int which) {
        printf("stress type=%u cols=%d rows=%d repeats=%d\n",t.type,t.cols,t.rows,n);
        int failures[3]={},maxBad[3]={},trials[3]={};
        for(int batch:{16,12,8,5,3,2}) {
            if(which==2 && batch<4) continue;
            auto x=input(t.cols,batch,false);
            Floats ref(t.rows*batch),out(ref.size());
            dot.linear(t,x.data(),ref.data(),batch);
            for(int r=0;r<n;r++) {
                int i=which;
                fast[i]->linear(t,x.data(),out.data(),batch);
                trials[i]++;
                int first=-1,last=-1,wrong=0;
                for(int j=0;j<int(ref.size());j++) {
                    if(std::isfinite(out[j]) && std::abs(ref[j]-out[j])<2e-5f*(1+std::abs(ref[j])))continue;
                    wrong++;
                    if(first<0) first=j;
                    last=j;
                }
                if(wrong) {
                    if(failures[i]<5) printf("DIFF %s batch=%d r=%d n=%d first=%d/%d last=%d/%d ref=%.8g out=%.8g\n",
                          kernelName(kernels[i]),batch,r,wrong,first/t.rows,first%t.rows,
                          last/t.rows,last%t.rows,ref[first],out[first]);
                    failures[i]++;
                    maxBad[i]=std::max(maxBad[i],wrong);
                }
            }
        }
        for(int i=0;i<3;i++) if(trials[i]) printf("stress %s wrong=%d/%d max_elements=%d total_fallbacks=%llu\n",
            kernelName(kernels[i]),failures[i],trials[i],maxBad[i],(unsigned long long)fast[i]->smeFallbacks);
        check(!failures[0] && !failures[1] && !failures[2],"unstable kernel");
    }
    void synthetic() {
        uint32_t seed=4321;
        for(uint32_t type:{Q8_0,Q4_K,Q5_K,Q6_K,IQ1_S,IQ2_XXS}) {
            int cols=2304,rows=128;
            size_t stride=rowBytes(type,cols);
            std::vector<byte> buf(rows*stride);
            for(auto &c:buf){seed=seed*1664525u+1013904223u;c=seed>>24;}
            const size_t block=rowBytes(type,type==Q8_0?32:256);
            for(size_t i=0;i<buf.size();i+=block) {
                Half h=asHalf(float(1+i%11)/256);
                std::memcpy(buf.data()+i+(type==Q6_K?208:0),&h,2);
                if(type==Q4_K || type==Q5_K) std::memcpy(buf.data()+i+2,&h,2);
            }
            Tensor t{buf.data(),type,cols,rows,1,stride};
            printf("testing type=%u\n",type);
            for(int batch:{1,2,3,4,5,8,9,12,15,16}) {
                checkOne(t,batch,false);
                if(batch==16) checkOne(t,batch,true);
            }
            for(int n:{127,126,16}) {t.rows=n;checkOne(t,11,false);}
        }
    }
    void bench(Tensor t,int rounds) {
        if(t.type!=Q8_0 && t.type!=Q4_K && t.type!=Q5_K && t.type!=Q6_K && t.type!=IQ1_S && t.type!=IQ2_XXS) return;
        printf("matrix type=%u cols=%d rows=%d\n",t.type,t.cols,t.rows);
        auto small=t;
        small.rows=std::min(small.rows,128);
        checkOne(small,9,true);
        for(int batch:{2,3,4,8,12,16}) {
            checkOne(t,batch,false);
            auto x=input(t.cols,batch,false);
            Floats out(batch*t.rows);
            std::vector<double> us[3];
            for(int r=0;r<rounds+2;r++) for(int j=0;j<3;j++) {
                int i=(j+r)%3;
                auto start=Clock::now();
                fast[i]->linear(t,x.data(),out.data(),batch);
                auto elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
                if(r>=2) us[i].push_back(elapsed);
            }
            printf("batch=%d us",batch);
            for(int i=0;i<3;i++) {
                std::sort(us[i].begin(),us[i].end());
                printf(" %s=%.1f",kernelName(fast[i]->choose(t,batch)),us[i][rounds/2]);
            }
            puts("");
        }
    }
};
} // namespace
int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        int n=argc>=3?std::stoi(argv[2]):6,rounds=argc>=4?std::stoi(argv[3]):9;
        check(hasDot() && rounds>=1 && rounds<=4096,"need Arm DotProd and 1-4096 rounds");
        printf("DotProd=1 I8MM=%d SME2_512=%d threads=%d rounds=%d\n",hasI8mm(),hasSme2(),n,rounds);
        Test test(n);
        if(argc==1 || std::string_view(argv[1])=="synthetic") test.synthetic();
        else {
            int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
            check(fd>=0,"open model");
            if(argc>=5 && (std::string_view(argv[4])=="deep" || std::string_view(argv[4])=="stress")) {
                deep::Archive a({&fd,1},deep::Open::Runtime);
                if(std::string_view(argv[4])=="stress") {
                    auto k=argc>5 && std::string_view(argv[5])=="i8mm"?1:2;
                    test.stress(a.layers.at(39).qA,rounds,k);
                    test.stress(a.layers.at(20).up,rounds,k);
                    close(fd);return 0;
                }
                Expert e(a.sources.at(32),1);
                for(auto t:{e.gate,e.down,a.layers.at(39).qA,a.layers.at(20).up}) test.bench(t,rounds);
                for(const auto &src:a.sources) {
                    if(src.gate.tensor.type!=IQ1_S) continue;
                    Expert iq(src,1);
                    test.bench(iq.gate,rounds);
                    break;
                }
            } else {
                Weights w(fd,false);
                auto &b=w.blocks.at(0);
                for(auto t:{b.q,b.gate,b.down}) test.bench(t,rounds);
            }
            close(fd);
        }
        printf("PASS %d comparisons max_rel_l2=%.8g calls dot=%llu i8mm=%llu sme2=%llu\n",
            test.checked,test.maxError,(unsigned long long)test.dot.dotCalls,
            (unsigned long long)test.i8.i8mmCalls,(unsigned long long)test.sme.smeCalls);
    } catch(const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
