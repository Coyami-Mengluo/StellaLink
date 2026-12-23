#include "deep.h"
#include <algorithm>
#include <exception>
#include <sys/mman.h>

namespace stella::deep {
namespace {
Options validate(Options o) {
    check(o.context>=64 && o.context<=Limit,"DeepSeek 上下文超出模型声明范围");
    check(o.batch>=1 && o.batch<=16 && o.cacheMiB>=0,"DeepSeek 批量或缓存参数无效");
    uint64_t needed=WorkingBytes+(o.kvFd>=0?16ull<<20:o.context*BytesPerToken)+8*SliceMaximum+
                    ((256ull+o.cacheMiB)<<20);
    check(!o.memoryLimit || needed<=o.memoryLimit,"DeepSeek 运行内存不足，请减小专家缓存");
    if(o.gpu!=Offload::None && o.gpu!=Offload::Dense) {
        Tensor head{nullptr,Q6_K,D,V,1,rowBytes(Q6_K,D)};
        needed+=extraBudget(head,o.gpu);
    }
    if(o.reference || o.threads<4 || (o.memoryLimit && needed+PrefetchBytes>o.memoryLimit))
        o.prefetchLayers=false;
    return o;
}
}
TextEngine::TextEngine(std::span<const int> fds,const Options &options):
    opt(validate(options)),archive(fds),tokenizer(std::move(archive.vocab)),runner(archive,opt,cancel) {
    runner.prefix.reserve(opt.context);
    if(opt.gpu!=Offload::None) {
        try {
            check(opt.gpu==Offload::Vulkan || opt.gpu==Offload::Graph,"DeepSeek 需要按层读取，仅支持输出层加速");
            check(runner.math.fast(),"输出层校验需要 Arm DotProd");
            const uint64_t base=WorkingBytes+(opt.kvFd>=0?16ull<<20:opt.context*BytesPerToken)+
                8*SliceMaximum+((256ull+opt.cacheMiB)<<20);
            check(!opt.memoryLimit || base+extraBudget(archive.head,opt.gpu)<=opt.memoryLimit,
                  "没有足够的内存为 DeepSeek 输出层分配 GPU 缓冲区");
            packed.resize(D/32);
            projection=Projection::make(archive.head,opt.gpu,runner.math);
        } catch(const std::exception &e) {fallback=e.what();}
        archive.headView->release();
    }
    if(opt.prefetchLayers) {
        // A file provider or an older Android kernel may not support this
        // advisory operation. Probe one real page before creating I/O workers.
        const auto *v=archive.layers.front().views.front();
        if(madvise(v->start,1,MADV_POPULATE_READ)==0) {
            try {
                readers=std::make_unique<Pool>(3);
                prefetchEnabled=true;
            }
            catch(const std::system_error &) { /* sequential path still works */ }
        }
    }
}
std::vector<int> TextEngine::encode(Bytes text,std::span<const int> cuts) const {
    return tokenizer.encode(text,cuts);
}
void TextEngine::runLayer(int layer,std::span<State> states,int pos) {
    runner.checkpoint();
    if(!prefetchEnabled || layer+1==Blocks) {
        runner.block(layer,states,pos);
        return;
    }
    const auto &next=archive.layers[layer+1];
    std::exception_ptr failure;
    // Pool lane 0 is the calling inference thread. The two persistent
    // workers populate disjoint pages of the next layer's shared matrices.
    // Keep the barrier on all exits, including cancellation and I/O errors.
    readers->parallel(3,[&](int lane,int) {
        if(!lane) {
            try {runner.block(layer,states,pos);}
            catch(...) {failure=std::current_exception();}
            return;
        }
        constexpr size_t tile=4ull<<20;
        size_t remaining=PrefetchBytes;
        for(auto v:next.views) {
            if(v->length<256*1024 || v->length>remaining) continue;
            remaining-=v->length;
            for(size_t i=(lane-1)*tile;i<v->length;i+=2*tile) {
                if(cancel.load(std::memory_order_relaxed)) return;
                auto base=static_cast<unsigned char *>(v->start)+i;
                if(madvise(base,std::min(tile,v->length-i),MADV_POPULATE_READ)!=0) {
                    prefetchEnabled.store(false,std::memory_order_relaxed);
                    return;
                }
            }
        }
    });
    if(failure) std::rethrow_exception(failure);
}
void TextEngine::abandonPrefix() {
    runner.prefix.clear();
    // The next layer may have been populated before a stop request.
    for(const auto &layer:archive.layers) layer.release();
    archive.headView->release();
}
void TextEngine::forward(std::span<const int> tokens,bool predict,const Stream &emit) {
    int pos=int(runner.prefix.size()),n=int(tokens.size());
    check(n>=1 && n<=opt.batch && pos+n<=opt.context,"DeepSeek 上下文已满");
    std::vector<State> states(n);
    for(int j=0;j<n;j++) runner.embed(states[j],tokens[j]);
    for(int layer=0;layer<Blocks;layer++) {
        runner.stats.layer=layer+1;
        emit("",std::min(pos,runner.stats.prompt),runner.stats);
        runLayer(layer,states,pos);
    }
    if(predict) {
        Floats out(D);
        Runner::collapse(states.back(),archive.norm,out.data());
        // Project the last position only. Bound active pages and cancellation
        // latency even when the output head is completely cold on storage.
        if(projection) {
            runner.checkpoint();
            quantize32(out.data(),packed.data(),int(packed.size()));
            try {
                projection->run(packed,logits.data());
                runner.stats.gpuCalls++;
            } catch(const std::exception &e) {projection.reset();fallback=e.what();}
        }
        constexpr int tile=16384;
        for(int first=0;!projection && first<V;first+=tile) {
            runner.checkpoint();
            Tensor part=archive.head;
            part.rows=std::min(tile,V-first);
            part.data+=first*part.stride;
            runner.math.linear(part,out.data(),logits.data()+first,1);
            archive.headView->release();
        }
    }
    runner.stats.layer=0;
    // A batch enters the reusable prefix only after all 40 layers completed.
    runner.prefix.insert(runner.prefix.end(),tokens.begin(),tokens.end());
}
Usage TextEngine::generate(const std::vector<int> &prompt,int limit,float temperature,
                           uint32_t seed,const Stream &emit,float topP) {
    // A sliding window can extend its intact prefix, but cannot rewind into discarded rows.
    auto &past=runner.prefix;
    if(prompt.size()<=past.size() || !std::equal(past.begin(),past.end(),prompt.begin())) past.clear();
    try {
        auto usage=generateText(opt,tokenizer,past,logits,cancel,prompt,limit,temperature,seed,emit,
            [&](std::span<const int> ids,bool predict,Usage &){forward(ids,predict,emit);},runner.stats,topP);
        if(usage.cancelled) abandonPrefix();
        usage.kvStorageBytes=runner.kv.allocatedBytes();
        return usage;
    } catch(...) {abandonPrefix();throw;}
}
void TextEngine::clear() {
    runner.prefix.clear();
    runner.kv.reset();
    for(auto &m:runner.memory) m={};
    for(auto &s:runner.selection) s={};
}
std::string TextEngine::backend() const {
    std::string path=runner.math.backend();
    if(projection) path+=" + "+projection->label();
    else if(!fallback.empty()) path+=" (回退原因 "+fallback+")";
    return path+(prefetchEnabled?" · 双路预读":" · 按层读取");
}
}
