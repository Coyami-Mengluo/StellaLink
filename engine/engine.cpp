#include "engine.h"
#include "delta.h"
#include "dense.h"
#include "cache.h"
#include "kv_store.h"
#ifdef STELLA_CUDA
#include "cuda_backend.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace stella {
namespace {
struct Slot {int pos; float weight;};
// Convert eight FP16 cache values at once. Keep products and reductions in
// FP32. Baseline AArch64 NEON supplies the conversions without FP16 arithmetic.
inline float keyScore(const Half *key,const float *query,int n,[[maybe_unused]] bool reference) {
    int i=0;
    float sum=0;
#ifdef __aarch64__
    if(!reference) {
        float32x4_t s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;
        for(;i+16<=n;i+=16) {
            auto a=vreinterpretq_f16_u16(vld1q_u16(key+i));
            auto b=vreinterpretq_f16_u16(vld1q_u16(key+i+8));
            s0=vfmaq_f32(s0,vcvt_f32_f16(vget_low_f16(a)),vld1q_f32(query+i));
            s1=vfmaq_f32(s1,vcvt_f32_f16(vget_high_f16(a)),vld1q_f32(query+i+4));
            s2=vfmaq_f32(s2,vcvt_f32_f16(vget_low_f16(b)),vld1q_f32(query+i+8));
            s3=vfmaq_f32(s3,vcvt_f32_f16(vget_high_f16(b)),vld1q_f32(query+i+12));
        }
        sum=vaddvq_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)));
    }
#endif
    for(;i<n;i++) sum+=query[i]*halfFloat(key[i]);
    return sum;
}
inline void addValue(float *out,const Half *v,float weight,int n) {
    int j=0;
#ifdef __aarch64__
    for(;j+8<=n;j+=8) {
        auto x=vreinterpretq_f16_u16(vld1q_u16(v+j));
        auto lo=vcvt_f32_f16(vget_low_f16(x));
        auto hi=vcvt_f32_f16(vget_high_f16(x));
        vst1q_f32(out+j,vfmaq_n_f32(vld1q_f32(out+j),lo,weight));
        vst1q_f32(out+j+4,vfmaq_n_f32(vld1q_f32(out+j+4),hi,weight));
    }
#endif
    for(;j<n;j++) out[j]+=weight*halfFloat(v[j]);
}
}

struct Engine::Impl {
    Options opt;
    Weights w;
    std::unique_ptr<Tokenizer> tokenizer;
    Math math;
    std::unique_ptr<Projection> projection;
    std::unique_ptr<DenseGpu> dense;
    double checkError=0;
    std::vector<Act> packedOutput;
    std::string fallback;
    ExpertCache cache;
#ifdef STELLA_CUDA
    std::unique_ptr<cuda::WeightStream> weightStream;
    void startCounters() {
        if(weightStream) weightStream->stats={};
    }
    void finishCounters(Usage &u) const {
        if(!weightStream) return;
        const auto &s=weightStream->stats;
        u.calls+=s.calls;
        u.hits+=s.hits;
        u.readBytes+=s.readBytes;
        u.cacheBytes=cache.allocated;
        u.gpuExpertHits=s.gpuExpertHits;
        u.gpuExpertCalls=s.gpuExpertCalls;
        u.expertUploadBytes=s.expertUploadBytes;
        u.layerUploadBytes=s.layerUploadBytes;
        u.expertReadMs=s.expertReadMs;
        u.expertCopyMs=s.expertCopyMs;
        u.routeWaitMs=s.routeWaitMs;
    }
#endif
    std::atomic_bool &cancel;
    KvStore kv;
    int tile=0;
    std::vector<Half> keys,values,newKeys,newValues;
    DeltaNet recurrent;
    Floats qGate,peaks,denominators;
    std::vector<int> prefix;
    Floats x,y,q,k,v,att,delta,gate,up,routed,subset,expertOut,logits,freq,cosines,sines;
    std::vector<float> headsScratch;
    int firstLayer=0,endLayer=0,gpuEnd=0,suffixPosition=0;
    uint64_t ownedWeights=0,ownedKv=0;
#ifdef _WIN32
    HostWeights host;
    uint64_t ramReserve=0,gpuWeights=0,gpuKv=0,expertLimit=0;
#endif

    Impl(int fd,const Options &options,std::atomic_bool &stopped):
        opt(options),w(fd,!opt.suffix),math(opt.threads,opt.reference,opt.packBatches,opt.batchKernel),
#ifdef _WIN32
        cache(w,0,opt.cut,opt.suffix),cancel(stopped) {
#else
        cache(w,opt.cacheMiB,opt.cut,opt.suffix),cancel(stopped) {
#endif
        check(opt.context>=64 && opt.context<=w.context,"上下文超出模型声明的范围");
        check(opt.batch>=1 && opt.batch<=16,"输入批量必须在 1–16 之间");
        check(opt.cacheMiB>=0,"专家缓存参数越界");
        check(opt.cut>=0 && opt.cut<w.layers && (!opt.suffix || opt.cut>0),"分层位置超出范围");
        check(!opt.cut || (!w.interval && w.kvLayers==w.layers &&
              (opt.gpu==Offload::None || opt.gpu==Offload::Dense)),
              "分层协同目前需要常规注意力和按层计算路径");
        firstLayer=opt.suffix?opt.cut:0;
        endLayer=opt.cut && !opt.suffix?opt.cut:w.layers;
        gpuEnd=endLayer;
        if(!opt.suffix) {
            tokenizer=std::make_unique<Tokenizer>(std::move(w.vocab));
            ownedWeights=w.embed.bytes()+w.norm.bytes()+(w.output.data==w.embed.data?0:w.output.bytes());
        }
        ownedWeights+=w.frequencies.bytes();
        uint64_t routedBytes=0;
        for(int i=firstLayer;i<endLayer;i++) {
            const auto &block=w.blocks[i];
            block.shared([&](const Tensor &t){ownedWeights+=t.bytes();});
            if(w.experts) routedBytes+=uint64_t(w.experts)*block.expertBytes();
        }
        size_t kvSize=opt.cut?uint64_t(endLayer-firstLayer)*opt.context*w.kvDim()*4:w.kvBytes(opt.context);
        ownedKv=kvSize;
        [[maybe_unused]] const uint64_t resident=opt.cut?ownedWeights:w.always;
        ownedWeights+=routedBytes;
#ifdef _WIN32
        // The Windows mapping faults in individual pages. Do not demand an
        // entire output matrix in host RAM when the head will live on GPU.
        uint64_t budget=w.stateBytes+8*w.maxExpert+(256ull<<20)+std::min<uint64_t>(w.layerBudget,32ull<<20);
        if(!opt.memoryLimit) opt.memoryLimit=budget+kvSize;
        check(budget<=opt.memoryLimit,"工作区超过内存预算，请提高内存预算或减小专家缓存");
        ramReserve=budget;
        if(opt.gpu==Offload::Dense) kv.pilot(kvSize);
#else
        uint64_t budget=w.stateBytes+(opt.streamWeights?w.layerBudget:resident)+(opt.kvFd>=0?16ull<<20:kvSize)+
                        (uint64_t(w.experts?opt.cacheMiB:0)<<20)+8*w.maxExpert+(256ull<<20);
        check(!opt.memoryLimit || budget<=opt.memoryLimit,"当前内存不足，可切换至存储模式或减小专家缓存");
        kv.init(kvSize,opt.kvFd);
#endif
        tile=std::min(1024,(4<<20)/w.kvDim());
        newKeys.resize(size_t(opt.batch)*w.kvDim());newValues.resize(newKeys.size());
        peaks.resize(opt.batch*w.heads);denominators.resize(peaks.size());
        int b=opt.batch;
        x.resize(b*w.dim); y.resize(x.size()); delta.resize(x.size());
        q.resize(b*w.qDim()); att.resize(q.size());
        k.resize(b*w.kvDim()); v.resize(k.size());
        gate.resize(b*std::max(w.hidden,w.sharedHidden));up.resize(gate.size());
        if(!opt.suffix) logits.resize(w.vocabSize);
        recurrent.init(w,b);
        if(w.interval) qGate.resize(2*q.size());
        if(w.experts) {
            routed.resize(w.experts*b);
            subset.resize(x.size());expertOut.resize(x.size());
        }
        headsScratch.resize(size_t(w.heads)*tile);
        freq.resize(w.rot);
        cosines.resize(b*w.rot);sines.resize(cosines.size());
        for(int j=0;j<w.rot/2;j++) {
            float factor=w.frequencies.data?w.frequencies.fp()[j]:1;
            check(std::isfinite(factor) && factor>0,"无效的旋转频率表");
            float exponent=-float(2*j)/w.rot;
            freq[j]=std::pow(w.theta,exponent)*w.ropeScale/factor;
            freq[j+w.rot/2]=std::pow(w.localTheta,exponent)*(w.gelu?1.f:w.ropeScale)/factor;
        }
        if(!opt.suffix) prefix.reserve(opt.context);
        if(opt.gpu==Offload::Dense) {
            try {
#ifdef STELLA_CUDA
                check(!w.experts || opt.cuda,"MoE 专家分派需要 CUDA");
#else
                check(!w.experts,"MoE 专家分派暂用 CPU");
#endif
                check((!opt.streamWeights || opt.gpuLimit) && (opt.kvFd<0 || opt.gpuContext>0),
                      "全层 Vulkan 需要稠密模型和足够的权重及 KV 内存");
                check(opt.gpuContext==0 || (opt.gpuContext>=64 && opt.gpuContext<=opt.context),
                      "GPU KV 预算越界");
#ifndef _WIN32
                check(math.fast(),"需要 CPU 量化内核进行校验");
                if(opt.gpuLimit && opt.streamWeights && !opt.suffix)
                    check(opt.memoryLimit>=budget && opt.gpuLimit<=opt.memoryLimit-budget,
                          "GPU 与 CPU 共享内存不足");
#endif
                uint64_t limit=opt.gpuLimit?opt.gpuLimit:
                    opt.memoryLimit?opt.memoryLimit-(192ull<<20)-w.stateBytes:5ull<<30;
#ifdef STELLA_CUDA
                int mixedEnd=gpuEnd;
#endif
                if(opt.gpuLimit && !opt.suffix && !w.interval && w.kvLayers==w.layers) {
                    // Keep the first contiguous layers plus embeddings/head on
                    // the GPU. At most two activation transfers per batch even
                    // when the remaining local layers do not fit in VRAM.
                    auto horizon=std::min(opt.gpuContext?opt.gpuContext:opt.context,4096);
                    auto row=4ull*w.kvDim()*horizon;
                    uint64_t bytes=(48ull<<20)+w.embed.bytes()+w.norm.bytes()+row+
                        (w.output.data==w.embed.data?0:w.output.bytes())+
                        uint64_t(4)*w.heads*opt.batch*horizon+4ull*w.vocabSize;
                    if(w.experts) bytes+=4ull*opt.batch*(w.dim*w.used+w.experts+2*w.used+
                            2*std::max(w.sharedHidden,w.used*w.hidden));
#ifdef STELLA_CUDA
                    const uint64_t fixed=bytes+row*(endLayer-1);
#endif
                    gpuEnd=0;
                    for(int i=0;i<endLayer;i++) {
                        bytes+=row;
                        bytes+=uint64_t(w.experts)*w.blocks[i].expertBytes();
                        w.blocks[i].shared([&](const Tensor &t){bytes+=t.bytes()+64;});
                        if(bytes>limit) break;
                        gpuEnd++;
                    }
#ifdef STELLA_CUDA
                    mixedEnd=gpuEnd;
                    if(opt.cuda && w.experts && opt.cudaAllLayers && gpuEnd<endLayer) {
                        // Keep all shared matrices and the complete attention
                        // path on GPU. Only selected expert planes travel.
                        const uint64_t common=fixed+ownedWeights-routedBytes-w.embed.bytes()-
                            w.norm.bytes()-(w.output.data==w.embed.data?0:w.output.bytes());
                        // A smaller prefill tile can retain CUDA compute on
                        // cards that cannot stage 16 top-k lists together.
                        int batch=opt.batch;
                        while(batch && common+w.maxExpert*std::min(w.experts,batch*w.used)>limit)
                            batch/=2;
                        if(batch) {
                            if(routedBytes>opt.memoryLimit) w.file.enableDirect();
                            opt.batch=batch;
                            weightStream=std::make_unique<cuda::WeightStream>(cache,cancel);
                            weightStream->residentEnd=endLayer;
                            gpuEnd=endLayer;
                        }
                    } else if(opt.cuda && !w.experts && opt.cudaAllLayers && gpuEnd<endLayer) {
                        // Keep a single reusable layer arena plus as many
                        // fully resident layers as the remaining budget permits.
                        uint64_t largest=0;
                        std::vector<uint64_t> layers(endLayer);
                        for(int i=0;i<endLayer;i++) {
                            w.blocks[i].shared([&](const Tensor &t){layers[i]+=(t.bytes()+63)&~uint64_t(63);});
                            largest=std::max(largest,layers[i]);
                        }
                        if(largest && fixed+largest<=limit) {
                            auto free=limit-fixed-largest;
                            int count=0;
                            while(count<endLayer && layers[count]<=free) free-=layers[count++];
                            if(count<endLayer) {
                                weightStream=std::make_unique<cuda::WeightStream>(cache,cancel);
                                weightStream->residentEnd=count;
                            }
                            gpuEnd=endLayer;
                        }
                    }
#endif
#ifdef _WIN32
                    check(gpuEnd>0,"显存预算不足以容纳词表和第一层");
#else
                    check(gpuEnd>0,"GPU 共享内存预算不足以容纳词表和第一层");
#endif
                }
                auto verifyVulkan=[&] {
                    check(w.denseEligible,"此模型的层结构或量化还不支持全层 Vulkan");
                    verifyDense(limit);
                };
#ifdef STELLA_CUDA
                if(opt.cuda) {
                    try {
                        check(!w.interval,"CUDA 暂不支持混合注意力");
                        try {verifyDense(limit);}
                        catch(const std::exception &err) {
                            if(!weightStream) throw;
                            dense.reset();prefix.clear();kv.reset();
                            weightStream.reset();
                            opt.batch=b;
                            gpuEnd=mixedEnd;
                            if(!gpuEnd) throw;
                            fallback=std::string("权重按需调入不可用，")+err.what();
                            verifyDense(limit);
                        }
                    } catch(const std::exception &err) {
                        dense.reset();prefix.clear();kv.reset();
                        weightStream.reset();
                        fallback=err.what();
                        opt.cuda=false;
                        verifyVulkan();
                    }
                } else
#endif
                verifyVulkan();
            } catch(const std::exception &err) {
                dense.reset();
                if(!fallback.empty()) fallback+="，";
                fallback+=err.what();
            }
            prefix.clear();kv.reset();
        } else if(opt.gpu!=Offload::None) {
            try {
                check(math.fast(),"需要 Arm DotProd 进行对照");
                check(!opt.memoryLimit || budget+extraBudget(w.output,opt.gpu)<=opt.memoryLimit,
                      "预留内存不足");
                packedOutput.resize(w.dim/32);
                projection=Projection::make(w.output,opt.gpu,math);
            } catch(const std::exception &err) {fallback=err.what();}
        }
#ifdef _WIN32
        planHost();
#endif
    }
#ifdef _WIN32
    void planHost() {
        int cpuStart=dense?gpuEnd:firstLayer;
        int hostStart=cpuStart;
        bool streaming=false;
#ifdef STELLA_CUDA
        streaming=dense && weightStream;
        if(streaming) hostStart=weightStream->residentEnd;
#endif
        const size_t unit=uint64_t(opt.context)*w.kvDim()*4;
        if(dense) {
            if(!opt.suffix)
                gpuWeights=w.embed.bytes()+w.norm.bytes()+(w.output.data==w.embed.data?0:w.output.bytes());
            for(int i=firstLayer;i<cpuStart;i++) {
                auto &layer=w.blocks[i];
                if(i<hostStart) layer.shared([&](const Tensor &t){gpuWeights+=t.bytes();});
                if(w.experts && !streaming) gpuWeights+=uint64_t(w.experts)*layer.expertBytes();
                if(layer.kvIndex>=0) gpuKv+=unit;
            }
        }
        const uint64_t cpuKv=ownedKv-gpuKv;
        const bool disk=opt.kvFd>=0;
        const uint64_t mandatory=(!disk && !opt.autoStorage)?cpuKv:0;
        check(mandatory<=opt.memoryLimit-ramReserve,"CPU KV 超过内存预算，请选择自动分配或缩短上下文");
        if(w.experts && (streaming || cpuStart<endLayer)) {
            if(ownedWeights-gpuWeights>opt.memoryLimit) w.file.enableDirect();
            const uint64_t spare=opt.memoryLimit-ramReserve-mandatory;
            // Even a too-large manual upper bound must leave room for
            // shared tensors, the active layer and CPU attention.
            const uint64_t cacheMax=opt.autoExperts?(streaming?spare*4/5:spare/2):
                std::min<uint64_t>(uint64_t(opt.cacheMiB)<<20,spare*4/5);
            expertLimit=cache.assignHostBudget(streaming?firstLayer:cpuStart,endLayer,cacheMax);
            ramReserve+=expertLimit;
        }
        const uint64_t available=opt.memoryLimit-ramReserve;
        // Budget in whole layers so neither K/V pairs nor an attention
        // read can straddle storage types. Give hot weights first choice
        // after saving a third for KV. All unused bytes return to KV.
        uint64_t target=disk?0:cpuKv;
        if(opt.autoStorage) target=std::min<uint64_t>(cpuKv,available/3/unit*unit);
        check(target<=available,"CPU KV 超过内存预算，请选择自动分配或缩短上下文");
        host.stage(w,hostStart,endLayer,!dense && !opt.suffix,available-target);
        uint64_t capacity=disk?0:std::min<uint64_t>(ownedKv,(available-host.allocated)/unit*unit);
        kv.partition(ownedKv,capacity,gpuKv);
    }
    void prepareHostFallback() {
        check(opt.autoStorage || opt.kvFd>=0 || kv.ramBytes()>=ownedKv,
              "回迁需要更多 CPU KV 内存，请启用自动分配或缩短上下文");
        kv.migrate();
    }
#endif
    void checkpoint() {
        if(cancel.load(std::memory_order_relaxed)) throw Cancelled{};
    }

    void verifyDense(uint64_t limit) {
        const int cut=opt.suffix?opt.cut:gpuEnd==w.layers?0:gpuEnd;
        // Check a multi-token prefill and a separate one-token extension
        // against the independent CPU graph before accepting the new backend.
        std::vector<int> ids={1,7,11,23,31,17,3,19,2,11,7,8,4};
        ids.resize(std::min<int>(opt.batch,ids.size()));
#ifdef STELLA_CUDA
        if(weightStream && w.experts) ids.resize(std::min<size_t>(ids.size(),3));
#endif
        check(w.vocabSize>32,"词表过小");
        int last=17;
        Usage ignored;
        const bool stream=opt.streamWeights;
        opt.streamWeights=true;
        Floats a,b,frontA,frontB,source;
        if(opt.suffix) {
            // Use nonzero deterministic hidden inputs. A worker must never
            // touch the embeddings or output matrix, even during validation.
            source.resize(ids.size()*w.dim);
            for(size_t i=0;i<source.size();i++)
                source[i]=(float((i*173+37)%997)-498.f)/256.f;
        }
        auto reference=[&](std::span<const int> input,Floats &ref,Floats &hidden) {
            if(opt.suffix) {
                int n=int(input.size());
                std::copy_n(source.data(),n*w.dim,x.data());
                cpuLayers(int(prefix.size()),n,ignored);
                ref.assign(x.data()+(n-1)*w.dim,x.data()+n*w.dim);
                prefix.insert(prefix.end(),input.begin(),input.end());
            } else {
                cpuForward(input,true,ignored,nullptr,gpuEnd);ref=logits;
                if(cut) hidden.assign(x.data(),x.data()+input.size()*w.dim);
            }
        };
        auto restore=[&] {
            opt.streamWeights=stream;
#ifdef _WIN32
            math.compareInt8=false;
#endif
        };
#ifdef _WIN32
        math.compareInt8=true;
#ifdef STELLA_CUDA
        if(opt.cuda) math.compareInt8=false;
#endif
#endif
        try {
            reference(ids,a,frontA);
            reference({&last,1},b,frontB);
        } catch(...) {restore();throw;}
        restore();
        kv.reset();prefix.clear();
        auto accuracy=[&](const float *actual,const Floats &ref) {
            double norm=0,diff=0;
            for(size_t i=0;i<ref.size();i++) {
                double f=ref[i],e=actual[i]-f;
                norm+=f*f;diff+=e*e;
            }
            double rel=std::sqrt(diff/std::max(1e-20,norm));
#ifdef STELLA_CUDA
            if(opt.cuda)
                check(rel<=.05,"CUDA 和 CPU 的输出偏差过大 ("+std::to_string(rel)+")");
            else
#endif
            check(rel<=.10,"全层 Vulkan 和 CPU 的输出偏差过大 ("+std::to_string(rel)+")");
            checkError=std::max(checkError,rel);
        };
        auto compare=[&](std::span<const int> input,int pos,const Floats &ref,const Floats &hidden) {
            if(opt.suffix) {
                dense->back(source.data(),int(input.size()),pos,x.data());
                accuracy(x.data(),ref);
            } else {
                if(cut) {
                    dense->front(input,pos,x.data());
                    accuracy(x.data(),hidden);
                    dense->finishRow(hidden.data()+hidden.size()-w.dim,logits.data());
                } else dense->run(input,pos,logits.data());
                accuracy(logits.data(),ref);
            }
        };
        auto attempt=[&](bool basic) {
#ifdef STELLA_CUDA
            if(opt.cuda)
                dense=cuda::create(w,opt.gpuContext?opt.gpuContext:opt.context,opt.batch,limit,cut,opt.suffix,weightStream.get());
            else
#endif
            dense=DenseGpu::create(w,opt.gpuContext?opt.gpuContext:opt.context,opt.batch,
                                  limit,opt.portable,basic,cut,opt.suffix);
            checkError=0;
            compare(ids,0,a,frontA);
            compare({&last,1},int(ids.size()),b,frontB);
        };
        try {attempt(false);}
        catch(const std::exception &e) {
#ifdef STELLA_CUDA
            if(opt.cuda) throw;
#endif
            // Retry a rejected pipeline or a numerical mismatch using only
            // Vulkan 1.1 core compute. Model and memory errors are definitive.
            std::string_view reason=e.what();
            if(reason.find("pipeline")==reason.npos && reason.find("shader module")==reason.npos &&
               reason.find("输出偏差")==reason.npos && reason.find("非有限值")==reason.npos) throw;
            dense.reset();
            attempt(true);
        }
    }

    void rotate(float *a,const float *scale,int count,int s,bool local) {
        const int n=w.rot/2;
        const float *cs=cosines.data()+((local?opt.batch:0)+s)*n;
        const float *sn=sines.data()+((local?opt.batch:0)+s)*n;
        for(int h=0;h<count;h++,a+=w.head) {
            if(scale) rms(a,scale,a,w.head,w.epsilon);
            for(int i=0;i<n;i++) {
                int lo=w.interleaved?2*i:i,hi=w.interleaved?lo+1:i+n;
                float l=a[lo],r=a[hi];
                a[lo]=l*cs[i]-r*sn[i];
                a[hi]=r*cs[i]+l*sn[i];
            }
        }
    }
    void attention(const Layer &l,int layer,int pos,int n) {
        const int kd=w.kvDim(),qd=w.qDim(),d=w.head;
        auto linear=[&](const Tensor &weight,const Tensor &bias,float *dest) {
            math.linear(weight,y.data(),dest,n);
            if(bias.data) for(int s=0;s<n;s++)
                for(int j=0;j<weight.rows;j++) dest[s*weight.rows+j]+=bias.fp()[j];
        };
        if(w.interval) {
            linear(l.q,l.qBias,qGate.data());
            for(int h=0;h<n*w.heads;h++)
                std::copy_n(qGate.data()+2*h*d,d,q.data()+h*d);
        } else linear(l.q,l.qBias,q.data());
        linear(l.k,l.kBias,k.data());linear(l.v,l.vBias,v.data());
        const size_t row=size_t(kd)*sizeof(Half),plane=size_t(opt.context)*row;
        const size_t offset=size_t(l.kvIndex-firstLayer)*2*plane;
        const bool local=w.local(layer);
        for(int s=0;s<n;s++) {
            rotate(q.data()+s*qd,l.qNorm.fp(),w.heads,s,local);
            rotate(k.data()+s*kd,l.kNorm.fp(),w.kvHeads,s,local);
            for(int i=0;i<kd;i++) {
                newKeys[s*kd+i]=asHalf(k[s*kd+i]);
                newValues[s*kd+i]=asHalf(v[s*kd+i]);
            }
        }
        kv.put(offset+pos*row,newKeys.data(),n*row);
        kv.put(offset+plane+pos*row,newValues.data(),n*row);
        const int end=pos+n;
        const int begin=local?std::max(0,pos+1-w.window):0;
        const bool oneTile=end-begin<=tile;
        for(int first=begin;first<end;first+=tile) {
            checkpoint();
            const int count=std::min(tile,end-first);
            const Half *kt=kv.view(offset+first*row,size_t(count)*kd,keys);
            const Half *vt=kv.view(offset+plane+first*row,size_t(count)*kd,values);
            math.pool.parallel(w.heads,[&](int lo,int hi) {
                for(int h=lo;h<hi;h++) {
                    const size_t base=size_t(h/(w.heads/w.kvHeads))*d;
                    float *weights=headsScratch.data()+size_t(h)*tile;
                    for(int s=0;s<n;s++) {
                        // Each query has its own causal and sliding-window bounds.
                        const int from=local?std::max(0,pos+s+1-w.window):0;
                        const int start=std::max(0,from-first);
                        const int len=std::min(count,pos+s+1-first);
                        if(len<=start) continue;
                        const float *query=q.data()+s*qd+h*d;
                        for(int i=start;i<len;i++) {
                            auto kh=kt+base+size_t(i)*kd;
                            float score=keyScore(kh,query,d,opt.reference)*w.attentionScale;
                            weights[i]=w.attCap?w.attCap*std::tanh(score/w.attCap):score;
                        }
                        float *o=att.data()+s*qd+h*d;
                        int id=s*w.heads+h;
                        if(first<=from) std::fill_n(o,d,0.f);
                        if(oneTile) softmax(weights+start,len-start);
                        else {
                            float peak=*std::max_element(weights+start,weights+len);
                            float sum=0;
                            if(first>from) {
                                peak=std::max(peak,peaks[id]);
                                float rescale=std::exp(peaks[id]-peak);
                                sum=denominators[id]*rescale;
                                for(int j=0;j<d;j++) o[j]*=rescale;
                            }
                            for(int i=start;i<len;i++) {
                                weights[i]=std::exp(weights[i]-peak);
                                sum+=weights[i];
                            }
                            peaks[id]=peak;
                            denominators[id]=sum;
                        }
                        for(int i=start;i<len;i++) {
                            auto vh=vt+base+size_t(i)*kd;
                            addValue(o,vh,weights[i],d);
                        }
                        if(!oneTile && first+len==pos+s+1)
                            for(int j=0;j<d;j++) o[j]/=denominators[id];
                    }
                }
            });
        }
        if(w.interval) for(int h=0;h<n*w.heads;h++)
            for(int j=0;j<d;j++) att[h*d+j]/=1+std::exp(-qGate[(2*h+1)*d+j]);
        math.linear(l.out,att.data(),delta.data(),n);
        if(l.outBias.data) for(int s=0;s<n;s++)
            for(int j=0;j<w.dim;j++) delta[s*w.dim+j]+=l.outBias.fp()[j];
    }

    void ffn(const Tensor &a,const Tensor &b,const Tensor &down,const float *input,float *to,int n) {
        math.linear(a,input,gate.data(),n);
        math.linear(b,input,up.data(),n);
        if(w.gelu) for(int j=0;j<n*a.rows;j++) {
            const float h=gate[j];
            gate[j]=up[j]*.5f*h*(1+std::tanh(.7978845608f*h*(1+.044715f*h*h)));
        } else for(int j=0;j<n*a.rows;j++) gate[j]=up[j]*(gate[j]/(1+std::exp(-gate[j])));
        math.linear(down,gate.data(),to,n);
    }
    void experts(const Layer &l,int layer,int n,Usage &usage) {
        math.linear(l.router,y.data(),routed.data(),n);
        std::vector<std::vector<Slot>> jobs(w.experts);
        std::vector<int> order,rank(w.experts);
        for(int s=0;s<n;s++) {
            auto scores=routed.data()+s*w.experts;
            for(int j=0;j<w.experts;j++) check(std::isfinite(scores[j]),"专家权重无效");
            std::iota(rank.begin(),rank.end(),0);
            std::partial_sort(rank.begin(),rank.begin()+w.used,rank.end(),[&](int a,int b){
                return scores[a]==scores[b]?a<b:scores[a]>scores[b];});
            if(!w.renormalize) softmax(scores,w.experts);
            float selected[32];
            for(int j=0;j<w.used;j++) selected[j]=scores[rank[j]];
            if(w.renormalize) softmax(selected,w.used);
            for(int j=0;j<w.used;j++) {
                int id=rank[j];
                if(jobs[id].empty()) order.push_back(id);
                jobs[id].push_back({s,selected[j]});
            }
        }
        if(w.sharedHidden) {
            ffn(l.sharedGate,l.sharedUp,l.sharedDown,y.data(),delta.data(),n);
            for(int s=0;s<n;s++) {
                float factor=1/(1+std::exp(-dot(y.data()+s*w.dim,l.sharedRouter.fp(),w.dim)));
                for(int j=0;j<w.dim;j++) delta[s*w.dim+j]*=factor;
            }
        } else std::fill(delta.begin(),delta.begin()+n*w.dim,0);
        // One read per unique routed expert. Always consume all selected
        // experts, even on a cold cache. The bounded window caps in-flight RAM.
        cache.prepare(layer,order);
        std::deque<ExpertCache::Ticket> tickets;
        size_t head=0;
        for(size_t j=0;j<order.size();j++) {
            checkpoint();
            while(head<order.size() && tickets.size()<5)
                tickets.emplace_back(cache.request(layer,order[head++],usage));
            auto part=cache.get(layer,tickets.front());
            tickets.pop_front();
            auto &slots=jobs[order[j]];
            for(size_t i=0;i<slots.size();i++)
                std::copy_n(y.data()+slots[i].pos*w.dim,w.dim,subset.data()+i*w.dim);
            ffn(part->gate,part->up,part->down,subset.data(),expertOut.data(),int(slots.size()));
            for(size_t i=0;i<slots.size();i++) {
                float *to=delta.data()+slots[i].pos*w.dim;
                const float *src=expertOut.data()+i*w.dim;
                for(int p=0;p<w.dim;p++) to[p]+=slots[i].weight*src[p];
            }
        }
        usage.cacheBytes=cache.allocated;
    }

    void cpuLayers(int pos,int n,Usage &usage,int begin=-1,int end=-1) {
        if(begin<0) begin=firstLayer;
        if(end<0) end=endLayer;
        const int dim=w.dim;
        for(int s=0;s<n;s++) {
            for(int local=0;local<=(w.window>0);local++) for(int j=0;j<w.rot/2;j++) {
                auto angle=float(pos+s)*freq[j+local*w.rot/2];
                size_t at=(local*opt.batch+s)*w.rot/2+j;
                cosines[at]=std::cos(angle);sines[at]=std::sin(angle);
            }
        }
        for(int i=begin;i<end;i++) {
            checkpoint();
            const auto &l=w.blocks[i];
            for(int s=0;s<n;s++) rms(x.data()+s*dim,l.attNorm.fp(),y.data()+s*dim,dim,w.epsilon);
            if(l.kvIndex<0) recurrent.apply(w,i,pos,n,y.data(),delta.data(),math);
            else attention(l,i,pos,n);
            if(l.postAtt.data) for(int s=0;s<n;s++)
                rms(delta.data()+s*dim,l.postAtt.fp(),delta.data()+s*dim,dim,w.epsilon);
            for(int j=0;j<n*dim;j++) x[j]+=delta[j];
            for(int s=0;s<n;s++) rms(x.data()+s*dim,l.ffnNorm.fp(),y.data()+s*dim,dim,w.epsilon);
            if(w.experts) experts(l,i,n,usage);
            else ffn(l.gate,l.up,l.down,y.data(),delta.data(),n);
            if(l.postFfn.data) for(int s=0;s<n;s++)
                rms(delta.data()+s*dim,l.postFfn.fp(),delta.data()+s*dim,dim,w.epsilon);
            if(opt.streamWeights) l.shared([&](const Tensor &t){w.file.dropPages(t.data,t.bytes());});
            for(int j=0;j<n*dim;j++) x[j]+=delta[j];
        }
    }
    void splitForward(std::span<const int> tokens,bool finalLogits,Usage &usage,const LayerExchange *exchange) {
        int pos=int(prefix.size());
        migrateIfNeeded(pos,int(tokens.size()));
        if(!dense) {
            cpuForward(tokens,finalLogits,usage,exchange);
            return;
        }
        checkpoint();
        dense->front(tokens,pos,x.data());
        usage.gpuCalls++;
        if(gpuEnd<endLayer) cpuLayers(pos,int(tokens.size()),usage,gpuEnd,endLayer);
        auto rows=std::span(x).first(tokens.size()*w.dim);
        auto last=rows.last(finalLogits?w.dim:0);
        checkpoint();
        if(exchange) (*exchange)(pos,int(tokens.size()),rows,last);
        checkpoint();
        if(finalLogits) {
            for(float f:last) check(std::isfinite(f),"协同计算返回无效数值");
            dense->finishRow(last.data(),logits.data());
            usage.gpuCalls++;
        }
        prefix.insert(prefix.end(),tokens.begin(),tokens.end());
    }
    void cpuForward(std::span<const int> tokens,bool finalLogits,Usage &usage,
                    const LayerExchange *exchange=nullptr,int end=-1) {
        const int n=int(tokens.size()),pos=int(prefix.size()),dim=w.dim;
        check(n>=1 && n<=opt.batch && n+pos<=opt.context,"上下文已满，请新建会话");
        for(int s=0;s<n;s++) {
            check(tokens[s]>=0 && tokens[s]<w.vocabSize,"无效 token");
            unpack(w.embed,tokens[s],x.data()+s*dim);
            if(opt.streamWeights) w.file.dropPages(w.embed.data+tokens[s]*w.embed.stride,w.embed.stride);
            if(w.embedScale!=1) for(int j=0;j<dim;j++) x[s*dim+j]*=w.embedScale;
        }
        cpuLayers(pos,n,usage,firstLayer,end);
        if(exchange) {
            checkpoint();
            auto last=std::span(x).subspan((n-1)*dim,finalLogits?dim:0);
            (*exchange)(pos,n,std::span(x).first(n*dim),last);
            checkpoint();
            for(float f:last) check(std::isfinite(f),"协同计算返回无效数值");
        }
        if(finalLogits) {
            rms(x.data()+(n-1)*dim,w.norm.fp(),y.data(),dim,w.epsilon);
            if(projection) {
                quantize32(y.data(),packedOutput.data(),int(packedOutput.size()));
                try {
                    projection->run(packedOutput,logits.data());
                    usage.gpuCalls++;
                } catch(const std::exception &err) {projection.reset();fallback=err.what();}
            }
            if(!projection) math.linear(w.output,y.data(),logits.data(),1);
            if(w.logitsCap) for(auto &v:logits) v=w.logitsCap*std::tanh(v/w.logitsCap);
            if(opt.streamWeights) w.file.dropPages(w.output.data,w.output.bytes());
        }
        prefix.insert(prefix.end(),tokens.begin(),tokens.end());
    }
    void migrateIfNeeded(int pos,int count) {
        if(dense && pos+count>dense->maxContext()) {
            checkpoint();
            try {
#ifdef _WIN32
                prepareHostFallback();
#endif
                dense->exportPrefix(kv,recurrent,opt.context,pos,cancel);
                fallback=kv.disk()?"GPU 缓存达到预算，KV 已转到存储辅助":"GPU 缓存达到预算，KV 已转到内存";
            } catch(...) {
                dense.reset();prefix.clear();kv.reset();
                fallback="GPU 缓存迁移中断";
                throw;
            }
            dense.reset();
        }
    }
    void forward(std::span<const int> tokens,bool finalLogits,Usage &usage) {
        migrateIfNeeded(int(prefix.size()),int(tokens.size()));
        if(dense) {
            checkpoint();
            try {
                if(gpuEnd<endLayer) {
                    splitForward(tokens,finalLogits,usage,nullptr);
                    return;
                }
                dense->run(tokens,int(prefix.size()),finalLogits?logits.data():nullptr);
                usage.gpuCalls++;
                prefix.insert(prefix.end(),tokens.begin(),tokens.end());
                return;
            } catch(const std::exception &err) {
                // Never read CPU KV for a prefix previously held only on GPU.
                dense.reset();fallback=err.what();
                auto old=std::move(prefix);
                prefix.clear();kv.reset();
#ifdef _WIN32
                prepareHostFallback();
#endif
                for(size_t pos=0;pos<old.size();pos+=opt.batch) {
                    checkpoint();
                    cpuForward(std::span(old).subspan(pos,std::min<size_t>(opt.batch,old.size()-pos)),false,usage);
                }
                usage.reused=0;
            }
        }
        cpuForward(tokens,finalLogits,usage);
    }
    Usage generate(const std::vector<int> &prompt,int limit,float temp,uint32_t seed,const Stream &emit,float topP) {
        check(!opt.cut && tokenizer,"分层会话必须通过协同接口运行");
        Usage usage;
        // A recurrent state cannot rewind to an arbitrary partial prefix.
        if(w.interval && (prompt.size()<=prefix.size() || !std::equal(prefix.begin(),prefix.end(),prompt.begin())))
            prefix.clear();
        try {
            auto result=generateText(opt,*tokenizer,prefix,logits,cancel,prompt,limit,temp,seed,emit,
                [&](std::span<const int> ids,bool predict,Usage &u){ forward(ids,predict,u); },usage,topP);
            if(w.interval && result.cancelled) prefix.clear();
            return result;
        } catch(...) {if(w.interval) prefix.clear();throw;}
    }
};
Engine::Engine(int fd,const Options &o) {impl=std::make_unique<Impl>(fd,o,cancel);}
Engine::~Engine()=default;
const Weights &Engine::weights() const {return impl->w;}
std::vector<int> Engine::encode(Bytes text,std::span<const int> ends) const {
    check(bool(impl->tokenizer),"后段节点不参与分词");
    return impl->tokenizer->encode(text,ends);
}
uint64_t Engine::weightBytes() const {return impl->ownedWeights;}
uint64_t Engine::sessionKvBytes() const {return impl->ownedKv;}
#ifdef _WIN32
MemoryPlan Engine::memoryPlan() const {
    auto &m=*impl;
    MemoryPlan p;
    p.ramLimit=m.opt.memoryLimit;
    p.reserved=m.ramReserve;
    if(m.dense) {
        p.gpuLayers=m.gpuEnd-m.firstLayer;
        p.gpuWeights=m.gpuWeights;
        p.gpuBytes=m.dense->bytes();
        p.gpuKv=m.gpuKv;
        p.activeGpuKv=(p.gpuKv/m.opt.context)*std::min(m.opt.context,m.dense->activeContext());
#ifdef STELLA_CUDA
        if(m.weightStream) {
            p.gpuExpertCapacity=m.weightStream->capacity;
            p.gpuExpertBytes=m.weightStream->resident;
            p.gpuWeights+=p.gpuExpertBytes;
        }
#endif
    }
    p.cpuLayers=m.endLayer-m.firstLayer-p.gpuLayers;
    p.ramWeights=m.host.bytes;
    p.fileWeights=m.ownedWeights-p.gpuWeights-p.ramWeights;
    p.ramKv=std::min<uint64_t>(m.ownedKv-p.gpuKv,m.kv.ramBytes());
    p.diskKv=m.ownedKv-p.gpuKv-p.ramKv;
    p.diskAllocated=m.kv.allocatedBytes();
    p.expertLimit=m.expertLimit;
    p.expertBytes=m.cache.allocated;
    p.directRead=m.w.file.directBytes.load(std::memory_order_relaxed);
    return p;
}
#endif
Usage Engine::generateSplit(const std::vector<int> &prompt,int limit,float temperature,uint32_t seed,
                            const Stream &output,float topP,const LayerExchange &exchange) {
    auto &m=*impl;
    check(m.opt.cut && !m.opt.suffix && m.tokenizer && exchange,"需要电脑端的前段会话");
    // A link is scoped to a single generation. Both peers must start at zero
    // even if a previous call finished locally but its final packet was lost.
    clear();
    Usage usage;
#ifdef STELLA_CUDA
    m.startCounters();
#endif
    try {
        auto result=generateText(m.opt,*m.tokenizer,m.prefix,m.logits,cancel,prompt,limit,temperature,seed,output,
            [&](std::span<const int> ids,bool predict,Usage &u){m.splitForward(ids,predict,u,&exchange);},usage,topP);
        result.kvStorageBytes=m.kv.allocatedBytes();
#ifdef STELLA_CUDA
        m.finishCounters(result);
#endif
        clear();
        return result;
    } catch(...) {clear();throw;}
}
void Engine::suffixStep(int position,int count,std::span<const float> input,std::span<float> result) {
    auto &m=*impl;
    check(m.opt.suffix && position>=0 && position==m.suffixPosition &&
          count>=1 && count<=m.opt.batch && position<=m.opt.context-count,"协同批次位置不连续或超过上下文");
    const size_t dim=m.w.dim;
    check(input.size()==dim*count && (result.empty() || result.size()==dim),"协同向量尺寸不匹配");
    for(float f:input) check(std::isfinite(f),"协同输入数值异常");
    m.suffixPosition=-1; // A cancelled/partial write can only be followed by reset or teardown.
    m.migrateIfNeeded(position,count);
    m.checkpoint();
    if(m.dense) {
        m.dense->back(input.data(),count,position,result.empty()?nullptr:result.data());
    } else {
        std::copy(input.begin(),input.end(),m.x.begin());
        Usage usage;
        m.cpuLayers(position,count,usage);
        if(!result.empty()) std::copy_n(m.x.data()+dim*(count-1),dim,result.data());
    }
    m.checkpoint();
    for(float f:result) check(std::isfinite(f),"协同输出数值异常");
    m.suffixPosition=position+count;
}
Usage Engine::generate(const std::vector<int> &prompt,int limit,float temperature,uint32_t seed,const Stream &output,float topP) {
#ifdef STELLA_CUDA
    impl->startCounters();
#endif
    auto u=impl->generate(prompt,limit,temperature,seed,output,topP);
#ifdef STELLA_CUDA
    impl->finishCounters(u);
#endif
    u.kvStorageBytes=impl->kv.allocatedBytes();
    return u;
}
void Engine::clear(){
    // Experts are immutable slices of this model. Only conversation state
    // is reset. Closing or replacing the model frees the bounded cache.
    impl->prefix.clear();
    impl->kv.reset();
    impl->suffixPosition=0;
    if(impl->dense) {
        try {impl->dense->clear();}
        catch(const std::exception &e) {
            impl->dense.reset();impl->fallback=e.what();
#ifdef _WIN32
            impl->prepareHostFallback();
#endif
        }
    }
}
std::string Engine::backend() const {
    std::string device="Vulkan · ";
#ifdef STELLA_CUDA
    if(impl->opt.cuda) device="CUDA · ";
    if(impl->dense && impl->weightStream)
        device+=std::to_string(impl->gpuEnd-impl->firstLayer)+" 层计算 · "+
            (impl->w.experts?"专家按需调入 · ":std::to_string(impl->weightStream->residentEnd)+" 层常驻，其余按需调入 · ");
#endif
    if(impl->dense) return device+(impl->gpuEnd<impl->endLayer?
        "GPU "+std::to_string(impl->gpuEnd)+" 层 + CPU "+std::to_string(impl->endLayer-impl->gpuEnd)+" 层 · ":
#ifdef STELLA_CUDA
        impl->weightStream?"":
#endif
        impl->opt.cut?"分层常驻 · ":"全层常驻 · ")+
        (impl->w.experts?"MoE · ":"")+impl->dense->computePath()+" · "+std::to_string(impl->dense->bytes()>>20)+
        " MiB · KV "+std::to_string(impl->dense->activeContext())+"/"+std::to_string(impl->dense->maxContext())+
        " · 校验误差 "+std::to_string(impl->checkError)+
        (impl->fallback.empty()?"":" (回退原因 "+impl->fallback+")");
    if(impl->projection) return impl->math.backend()+" + "+impl->projection->label();
    std::string cpu=impl->math.backend();
    if(!impl->fallback.empty()) cpu+=" (回退原因 "+impl->fallback+")";
    return cpu;
}
} // namespace stella
