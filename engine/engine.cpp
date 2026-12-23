#include "engine.h"
#include "delta.h"
#include "dense.h"
#include "cache.h"
#include "kv_store.h"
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
inline float keyScore(const Half *key,const float *query,int n,bool reference) {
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
    Tokenizer tokenizer;
    Math math;
    std::unique_ptr<Projection> projection;
    std::unique_ptr<DenseGpu> dense;
    double checkError=0;
    std::vector<Act> packedOutput;
    std::string fallback;
    ExpertCache cache;
    std::atomic_bool &cancel;
    KvStore kv;
    int tile=0;
    std::vector<Half> keys,values,newKeys,newValues;
    DeltaNet recurrent;
    Floats qGate,peaks,denominators;
    std::vector<int> prefix;
    Floats x,y,q,k,v,att,delta,gate,up,routed,subset,expertOut,logits,freq,cosines,sines;
    std::vector<float> headsScratch;

    Impl(int fd,const Options &options,std::atomic_bool &stopped):
        opt(options),w(fd,true),tokenizer(std::move(w.vocab)),math(opt.threads,opt.reference,opt.packBatches,opt.batchKernel),
        cache(w,opt.cacheMiB),cancel(stopped) {
        check(opt.context>=64 && opt.context<=w.context,"上下文超出模型声明的范围");
        check(opt.batch>=1 && opt.batch<=16,"输入批量必须在 1–16 之间");
        check(opt.cacheMiB>=0,"专家缓存参数越界");
        size_t kvSize=w.kvBytes(opt.context);
        uint64_t budget=w.stateBytes+(opt.streamWeights?w.layerBudget:w.always)+(opt.kvFd>=0?16ull<<20:kvSize)+
                        (uint64_t(w.experts?opt.cacheMiB:0)<<20)+8*w.maxExpert+(256ull<<20);
        check(!opt.memoryLimit || budget<=opt.memoryLimit,"当前内存不足，可切换至存储模式或减小专家缓存");
        kv.init(kvSize,opt.kvFd);
        tile=std::min(1024,(4<<20)/w.kvDim());
        newKeys.resize(size_t(opt.batch)*w.kvDim());newValues.resize(newKeys.size());
        peaks.resize(opt.batch*w.heads);denominators.resize(peaks.size());
        int b=opt.batch;
        x.resize(b*w.dim); y.resize(x.size()); delta.resize(x.size());
        q.resize(b*w.qDim()); att.resize(q.size());
        k.resize(b*w.kvDim()); v.resize(k.size());
        gate.resize(b*std::max(w.hidden,w.sharedHidden));up.resize(gate.size());
        logits.resize(w.vocabSize);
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
        prefix.reserve(opt.context);
        if(opt.gpu==Offload::Dense) {
            try {
                check(!w.experts && !opt.streamWeights && (opt.kvFd<0 || opt.gpuContext>0),
                      "全层 Vulkan 需要稠密模型和足够的权重及 KV 内存");
                check(opt.gpuContext==0 || (opt.gpuContext>=64 && opt.gpuContext<=opt.context),
                      "GPU KV 预算越界");
                check(math.fast(),"需要 CPU 量化内核进行校验");
                uint64_t limit=opt.memoryLimit?opt.memoryLimit-(192ull<<20)-w.stateBytes:5ull<<30;
                check(w.denseEligible,"此模型的层结构或量化还不支持全层 Vulkan");
                verifyDense(limit);
            } catch(const std::exception &err) {
                dense.reset();fallback=err.what();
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
    }
    void checkpoint() {
        if(cancel.load(std::memory_order_relaxed)) throw Cancelled{};
    }

    void verifyDense(uint64_t limit) {
        // Check a multi-token prefill and a separate one-token extension
        // against the independent CPU graph before accepting the new backend.
        std::vector<int> ids={1,7,11,23,31,17,3,19,2,11,7,8,4};
        ids.resize(std::min<int>(opt.batch,ids.size()));
        check(w.vocabSize>32,"词表过小");
        int last=17;
        Usage ignored;
        opt.streamWeights=true;
        Floats a,b;
        try {
            cpuForward(ids,true,ignored);a=logits;
            cpuForward({&last,1},true,ignored);b=logits;
        } catch(...) {opt.streamWeights=false;throw;}
        opt.streamWeights=false;
        kv.reset();prefix.clear();
        auto compare=[&](std::span<const int> input,int pos,const Floats &ref) {
            dense->run(input,pos,logits.data());
            double norm=0,diff=0;
            for(size_t i=0;i<ref.size();i++) {
                double f=ref[i],e=logits[i]-f;
                norm+=f*f;diff+=e*e;
            }
            double rel=std::sqrt(diff/std::max(1e-20,norm));
            check(rel<=.10,"全层 Vulkan 和 CPU 的输出偏差过大 ("+std::to_string(rel)+")");
            checkError=std::max(checkError,rel);
        };
        auto attempt=[&](bool basic) {
            dense=DenseGpu::create(w,opt.gpuContext?opt.gpuContext:opt.context,opt.batch,limit,opt.portable,basic);
            checkError=0;
            compare(ids,0,a);
            compare({&last,1},int(ids.size()),b);
        };
        try {attempt(false);}
        catch(const std::exception &e) {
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
        const size_t offset=size_t(l.kvIndex)*2*plane;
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

    void cpuForward(std::span<const int> tokens,bool finalLogits,Usage &usage) {
        const int n=int(tokens.size()),pos=int(prefix.size()),dim=w.dim;
        check(n>=1 && n<=opt.batch && n+pos<=opt.context,"上下文已满，请新建会话");
        for(int s=0;s<n;s++) {
            check(tokens[s]>=0 && tokens[s]<w.vocabSize,"无效 token");
            unpack(w.embed,tokens[s],x.data()+s*dim);
            if(opt.streamWeights) w.file.dropPages(w.embed.data+tokens[s]*w.embed.stride,w.embed.stride);
            if(w.embedScale!=1) for(int j=0;j<dim;j++) x[s*dim+j]*=w.embedScale;
            for(int local=0;local<=(w.window>0);local++) for(int j=0;j<w.rot/2;j++) {
                auto angle=float(pos+s)*freq[j+local*w.rot/2];
                size_t at=(local*opt.batch+s)*w.rot/2+j;
                cosines[at]=std::cos(angle);sines[at]=std::sin(angle);
            }
        }
        for(int i=0;i<w.layers;i++) {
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
    void forward(std::span<const int> tokens,bool finalLogits,Usage &usage) {
        if(dense && prefix.size()+tokens.size()>size_t(dense->maxContext())) {
            checkpoint();
            try {
                dense->exportPrefix(kv,recurrent,opt.context,int(prefix.size()),cancel);
                fallback=kv.disk()?"GPU 缓存达到预算，KV 已转到存储":"GPU 缓存达到预算，KV 已转到内存";
            } catch(...) {
                dense.reset();prefix.clear();kv.reset();
                fallback="GPU 缓存迁移中断";
                throw;
            }
            dense.reset();
        }
        if(dense) {
            checkpoint();
            try {
                dense->run(tokens,int(prefix.size()),finalLogits?logits.data():nullptr);
                usage.gpuCalls++;
                prefix.insert(prefix.end(),tokens.begin(),tokens.end());
                return;
            } catch(const std::exception &err) {
                // Never read CPU KV for a prefix previously held only on GPU.
                dense.reset();fallback=err.what();
                auto old=std::move(prefix);
                prefix.clear();kv.reset();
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
        Usage usage;
        // A recurrent state cannot rewind to an arbitrary partial prefix.
        if(w.interval && (prompt.size()<=prefix.size() || !std::equal(prefix.begin(),prefix.end(),prompt.begin())))
            prefix.clear();
        try {
            auto result=generateText(opt,tokenizer,prefix,logits,cancel,prompt,limit,temp,seed,emit,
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
    return impl->tokenizer.encode(text,ends);
}
Usage Engine::generate(const std::vector<int> &prompt,int limit,float temperature,uint32_t seed,const Stream &output,float topP) {
    auto u=impl->generate(prompt,limit,temperature,seed,output,topP);
    u.kvStorageBytes=impl->kv.allocatedBytes();
    return u;
}
void Engine::clear(){
    // Experts are immutable slices of this model. Only conversation state
    // is reset. Closing or replacing the model frees the bounded cache.
    impl->prefix.clear();
    impl->kv.reset();
    if(impl->dense) {
        try {impl->dense->clear();}
        catch(const std::exception &e) {impl->dense.reset();impl->fallback=e.what();}
    }
}
std::string Engine::backend() const {
    if(impl->dense) return "Vulkan · 全层常驻 · "+impl->dense->computePath()+" · "+std::to_string(impl->dense->bytes()>>20)+
        " MiB · KV "+std::to_string(impl->dense->activeContext())+"/"+std::to_string(impl->dense->maxContext())+
        " · 校验误差 "+std::to_string(impl->checkError);
    if(impl->projection) return impl->math.backend()+" + "+impl->projection->label();
    std::string cpu=impl->math.backend();
    if(!impl->fallback.empty()) cpu+=" (回退原因 "+impl->fallback+")";
    return cpu;
}
} // namespace stella
