#include "engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace stella {
using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}

void softmax(float *v,int n) {
    float m=*std::max_element(v,v+n),sum=0;
    for(int i=0;i<n;i++) {v[i]=std::exp(v[i]-m);sum+=v[i];}
    for(int i=0;i<n;i++) v[i]/=sum;
}

static int sample(Floats &logits,float temperature,float topP,std::mt19937 &rng) {
    for(float v:logits) if(!std::isfinite(v)) throw std::runtime_error("推理数值异常，已停止生成");
    if(temperature<0.001f || topP==0.f) return int(std::max_element(logits.begin(),logits.end())-logits.begin());
    std::vector<int> candidates(logits.size());
    std::iota(candidates.begin(),candidates.end(),0);
    const int k=std::min(40,int(candidates.size()));
    std::partial_sort(candidates.begin(),candidates.begin()+k,candidates.end(),
                      [&](int a,int b){return logits[a]>logits[b];});
    Floats p(k);
    for(int j=0;j<k;j++) p[j]=logits[candidates[j]]/temperature;
    softmax(p.data(),k);
    float mass=0; int count=0;
    while(count<k && mass<topP) mass+=p[count++];
    std::uniform_real_distribution<float> roll(0,mass);
    float value=roll(rng);
    for(int j=0;j<count;j++) if((value-=p[j])<=0) return candidates[j];
    return candidates[count-1];
}


Usage generateText(const Options &opt,const Tokenizer &tokenizer,std::vector<int> &prefix,
                   Floats &logits,std::atomic_bool &cancel,const std::vector<int> &prompt,
                   int limit,float temp,uint32_t seed,const Stream &emit,const Step &forward,
                   Usage &usage,float topP) {
    return generateTokens(opt,[&](int id){return tokenizer.stop(id);},
        [&](int id)->std::string_view{return tokenizer.decode(id);},prefix,logits,cancel,prompt,limit,temp,seed,
        emit,forward,usage,topP);
}

Usage generateTokens(const Options &opt,const StopToken &stop,const Piece &piece,std::vector<int> &prefix,
                     Floats &logits,std::atomic_bool &cancel,const std::vector<int> &prompt,
                     int limit,float temp,uint32_t seed,const Stream &emit,const Step &forward,
                     Usage &usage,float topP) {
    check(!prompt.empty() && prompt.size()<size_t(opt.context),
          "对话已占用 "+std::to_string(prompt.size())+" 个 token，超出当前上下文。请新建对话或缩短输入。");
    check(limit>=0 && temp>=0 && temp<=2 && topP>=0 && topP<=1,"生成参数超出范围");
    usage={}; usage.prompt=int(prompt.size());
    while(usage.reused<int(prefix.size()) && usage.reused<usage.prompt-1 &&
          prefix[usage.reused]==prompt[usage.reused]) usage.reused++;
    prefix.resize(usage.reused);
    auto start=Clock::now(),last=start;
    std::vector<double> latency;
    std::mt19937 rng(seed);
    auto checkpoint=[&]{ if(cancel.load(std::memory_order_relaxed)) throw Cancelled{}; };
    try {
        emit("",int(prefix.size()),usage);
        for(int off=usage.reused;off<usage.prompt;off+=opt.batch) {
            checkpoint();
            int n=std::min(opt.batch,usage.prompt-off);
            forward(std::span(prompt).subspan(off,n),off+n==usage.prompt,usage);
            usage.prefill=elapsed(start);
            emit("",off+n,usage);
        }
        int remaining=opt.context-usage.prompt;
        int maxTokens=limit?std::min(limit,remaining):remaining;
        for(int i=0;i<maxTokens;i++) {
            checkpoint();
            int id=sample(logits,temp,topP,rng);
            if(stop(id)) {usage.ended=true;break;}
            if(i==0) usage.first=elapsed(start);
            else {latency.push_back(elapsed(last));usage.decode=elapsed(start)-usage.first;}
            last=Clock::now();
            usage.generated++;
            emit(piece(id),usage.prompt,usage);
            checkpoint();
            if(i+1<maxTokens) forward(std::span<const int>(&id,1),true,usage);
        }
    } catch(const Cancelled &) {
        usage.cancelled=true;
    }
    if(!latency.empty()) {
        std::sort(latency.begin(),latency.end());
        usage.p95=latency[size_t(std::ceil(latency.size()*0.95))-1];
    }
    return usage;
}
}
