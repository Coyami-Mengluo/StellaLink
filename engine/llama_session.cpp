#include "llama_session.h"
#include "llama_api.h"
#include "reader.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_set>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace stella::compat {
namespace {
constexpr size_t MiB=1ull<<20;
using File=std::unique_ptr<FILE,decltype(&std::fclose)>;
using Model=std::unique_ptr<llama_model,decltype(&::llama_model_free)>;
using Context=std::unique_ptr<llama_context,decltype(&::llama_free)>;
using Batch=std::unique_ptr<llama_batch_ext,decltype(&::llama_batch_ext_free)>;

File stream(int fd) {
#ifdef _WIN32
    int copy=_dup(fd);
    check(copy>=0,"无法复制模型句柄");
    auto f=_fdopen(copy,"rb");
    if(!f) _close(copy);
#else
    int copy=dup(fd);
    check(copy>=0,"无法复制模型句柄");
    auto f=fdopen(copy,"rb");
    if(!f) close(copy);
#endif
    File result(f,std::fclose);
    check(f && std::fseek(f,0,SEEK_SET)==0,"模型需要可随机读取的文件");
    return result;
}

// Keep the existing bounded index checks even for engine-specific files.
// This is a structural preflight. The llama.cpp loader checks the model
// family, vocabulary and architecture-specific tensors separately.
Metadata scan(const Mapped &file) {
    Reader r(file);
    check(r.num<uint32_t>()==0x46554747,"文件不是 GGUF");
    auto version=r.num<uint32_t>();
    auto nt=r.num<uint64_t>(),nk=r.num<uint64_t>();
    check((version==2 || version==3) && nt && nt<=65536 && nk && nk<=16384,"GGUF 索引无效");
    Metadata m;
    m.size=file.size;
    std::unordered_map<std::string,double> scalar;
    std::unordered_set<std::string> keys;
    bool think=false,stop=false,imStart=false,imEnd=false,toggle=false;
    for(size_t i=0;i<nk;i++) {
        auto key=r.str(512);
        check(keys.emplace(key).second,"重复的 GGUF 元数据");
        auto type=r.num<uint32_t>();
        if(type==8) {
            auto value=r.str(8*MiB);
            if(key=="general.architecture") m.arch=value;
            else if(key=="general.name") m.name=value.substr(0,128);
            else if(key=="tokenizer.chat_template") toggle=value.find("enable_thinking")!=value.npos;
        } else if(type==9) {
            auto kind=r.num<uint32_t>();
            auto n=r.num<uint64_t>();
            check(n<=1048576,"GGUF 元数据数组越界");
            if(key=="tokenizer.ggml.tokens") {
                check(kind==8 && n>32 && n<=1048576,"词表无效");
                m.vocab=int(n);
                for(size_t j=0;j<n;j++) {
                    auto t=r.str(65536);
                    think|=t=="<think>";stop|=t=="</think>";
                    imStart|=t=="<|im_start|>";imEnd|=t=="<|im_end|>";
                }
            } else r.skipArray(kind,n);
        } else scalar.emplace(key,r.scalar(type));
    }
    check(!m.arch.empty() && m.arch.size()<96 && m.vocab,"请使用包含词表的 GGUF 文本模型");
    if(m.name.empty()) m.name=m.arch;
    m.thinking=toggle && think && stop && imStart && imEnd;
    auto number=[&](const std::string &key,int fallback,int lo,int hi) {
        auto it=scalar.find(key);
        double value=it!=scalar.end()?it->second:fallback;
        check(value>=lo && value<=hi && value==std::floor(value),"GGUF 参数异常 "+key);
        return int(value);
    };
    number("split.count",1,0,1);
    auto p=m.arch+".";
    check(!scalar.contains(p+"pooling_type") && number(p+"attention.causal",1,0,1),
          "请使用因果语言模型");
    m.context=number(p+"context_length",0,64,16777216);
    m.layers=number(p+"block_count",0,1,1024);
    m.dim=number(p+"embedding_length",0,16,131072);
    m.experts=number(p+"expert_count",0,0,4096);
    m.used=number(p+"expert_used_count",0,0,m.experts);
    int heads=number(p+"attention.head_count",1,0,4096);
    int kv=number(p+"attention.head_count_kv",heads,0,4096);
    int head=number(p+"attention.key_length",std::max(1,m.dim/std::max(1,heads)),1,131072);
    int value=number(p+"attention.value_length",head,1,131072);
    m.kv=size_t(m.layers)*2*std::max(1,kv)*(head+value);
    check(m.kv<=(1ull<<30),"KV 估算过大");
    size_t align=number("general.alignment",32,8,65536);
    check((align&(align-1))==0,"GGUF 对齐无效");
    std::unordered_map<uint32_t,size_t> sizes;
    std::vector<std::pair<uint64_t,size_t>> ranges;
    keys.clear();
    for(size_t i=0;i<nt;i++) {
        auto key=r.str(512);
        check(!key.empty() && keys.insert(key).second,"重复的 GGUF 张量");
        auto rank=r.num<uint32_t>();
        check(rank>=1 && rank<=4,"不支持的张量维度");
        uint64_t cols=0,rows=1;
        for(unsigned j=0;j<rank;j++) {
            auto n=r.num<uint64_t>();
            check(n>0 && n<=int64_t(1)<<28,"张量尺寸越界");
            if(!j) cols=n;
            else {
                check(rows<=file.size/n,"张量大小异常");
                rows*=n;
            }
        }
        auto kind=r.num<uint32_t>();
        auto offset=r.num<uint64_t>();
        auto width=rowBytes(kind,int(cols));
        check(width && rows<=file.size/width && offset<file.size && offset%align==0,"张量范围无效");
        auto len=width*rows;
        m.largest=std::max<size_t>(m.largest,len);
        sizes[kind]+=len;
        ranges.emplace_back(offset,len);
    }
    size_t start=(r.offset(file)+align-1)&~(align-1);
    std::sort(ranges.begin(),ranges.end());
    uint64_t prev=0;
    for(auto [offset,len]:ranges) {
        check(offset>=prev && offset+start<=file.size && len<=file.size-start-offset,"GGUF 缺损或权重重叠");
        prev=offset+len;
    }
    m.quant=int(std::max_element(sizes.begin(),sizes.end(),[](auto a,auto b){return a.second<b.second;})->first);
    return m;
}

void validate(Api &a,const llama_model *m,const Metadata &meta) {
    check(m,"llama.cpp 无法打开模型，请核对架构、量化和文件完整性");
    check(a.llama_model_has_decoder(m) && !a.llama_model_has_encoder(m),"llama.cpp 仅支持文本生成模型");
    auto vocab=a.llama_model_get_vocab(m);
    check(vocab && a.llama_vocab_n_tokens(vocab)==meta.vocab,"llama.cpp 词表与 GGUF 不符");
}

// Map only trusted template cuts to control tokens. Literal markers typed
// by a user are tokenized with parse_special=false, including via the LAN API.
std::string_view marker(int chat,int id) {
    constexpr std::string_view qwen[]={"<|im_start|>","<|im_end|>","<think>","</think>","","","<tool_call>","</tool_call>"};
    constexpr std::string_view deep[]={"<｜User｜>","<｜Assistant｜>","<think>","</think>","","","<｜System｜>"};
    constexpr std::string_view llama[]={"<|start_header_id|>","<|end_header_id|>","<|eot_id|>"};
    constexpr std::string_view phi[]={"<|user|>","<|assistant|>","<|system|>","<|end|>"};
    constexpr std::string_view gemma[]={"<start_of_turn>","<end_of_turn>"};
    std::span<const std::string_view> keys;
    switch(Chat(chat)) {
        case Chat::Qwen:case Chat::Qwen4:case Chat::ChatML:keys=qwen;break;
        case Chat::Deep:case Chat::Distill:keys=deep;break;
        case Chat::Llama3:keys=llama;break;
        case Chat::Phi:keys=phi;break;
        case Chat::Gemma:keys=gemma;break;
        default:break;
    }
    check(id>=0 && size_t(id)<keys.size() && !keys[id].empty(),"llama.cpp 对话标记无效");
    return keys[id];
}

class Local final:public Session {
    Api &a=Api::get();
    File file;
    Options opt;
    int chat;
    Metadata meta;
    ggml_backend_dev_t devices[2]{};
    Model model{nullptr,a.llama_model_free};
    Context ctx{nullptr,a.llama_free};
    Batch batch{nullptr,a.llama_batch_ext_free};
    const llama_vocab *vocab=nullptr;
    std::vector<int> prefix;
    Floats logits;
    std::vector<char> decoded;
    std::unordered_set<int> extraStops;
    std::string label;
    bool gpu=false,recurrent=false;

    bool start(ggml_backend_dev_t device,int layers) {
        check(std::fseek(file.get(),0,SEEK_SET)==0,"无法定位模型");
        auto params=a.llama_model_default_params();
        devices[0]=device;
        params.devices=devices;
        params.split_mode=LLAMA_SPLIT_MODE_NONE;
        params.main_gpu=0;
        params.n_gpu_layers=layers;
        params.load_mode=LLAMA_LOAD_MODE_MMAP;
        params.use_extra_bufts=meta.size<opt.memoryLimit/2;
        params.progress_callback=[](float,void *){return true;};
        Model loaded(a.llama_model_load_from_file_ptr(file.get(),params),a.llama_model_free);
        if(!loaded) return false;
        validate(a,loaded.get(),meta);
        check(opt.context<=a.llama_model_n_ctx_train(loaded.get()),"上下文超过 llama.cpp 读取的模型上限");
        auto paramsCtx=a.llama_context_default_params();
        paramsCtx.n_ctx=opt.context;
        paramsCtx.n_batch=paramsCtx.n_ubatch=opt.batch;
        paramsCtx.n_threads=paramsCtx.n_threads_batch=opt.threads;
        paramsCtx.n_seq_max=1;
        paramsCtx.offload_kqv=paramsCtx.op_offload=device!=nullptr;
        paramsCtx.abort_callback=[](void *p){return static_cast<Local*>(p)->cancel.load(std::memory_order_relaxed);};
        paramsCtx.abort_callback_data=this;
        Context state(a.llama_init_from_model(loaded.get(),paramsCtx),a.llama_free);
        if(!state) return false;
        Batch work(a.llama_batch_ext_init(state.get()),a.llama_batch_ext_free);
        check(work!=nullptr,"llama.cpp 无法创建输入批次");
        model=std::move(loaded);ctx=std::move(state);batch=std::move(work);
        gpu=device!=nullptr;
        vocab=a.llama_model_get_vocab(model.get());
        recurrent=a.llama_model_is_recurrent(model.get()) || a.llama_model_is_hybrid(model.get());
        return true;
    }

    void append(std::vector<int> &out,std::string_view text,bool special) const {
        if(text.empty()) return;
        check(text.size()<=(16u<<20),"输入过长");
        int count=a.llama_tokenize(vocab,text.data(),int(text.size()),nullptr,0,false,special);
        check(count!=INT32_MIN && count<=0,"llama.cpp 分词长度异常");
        if(!count) return;
        size_t start=out.size();
        check(start+size_t(-count)<=16777216,"分词结果过长");
        out.resize(start-count);
        int got=a.llama_tokenize(vocab,text.data(),int(text.size()),out.data()+start,-count,false,special);
        check(got==-count,"llama.cpp 无法完成分词");
    }
    std::vector<int> messages(std::string_view text,std::span<const int> cuts) const {
        check(cuts.size()%2==0 && cuts.size()<=8192,"对话消息数量无效");
        std::vector<llama_chat_message> list;
        std::vector<std::string> markers;
        std::vector<std::string_view> contents;
        markers.reserve(cuts.size()/2);
        size_t offset=0;
        for(size_t i=0;i<cuts.size();i+=2) {
            int role=cuts[i],end=cuts[i+1];
            check(role<=-101 && role>=-103 && end>0 && size_t(end)>offset && size_t(end)<=text.size(),
                  "对话角色或内容无效");
            markers.emplace_back("STELLALINK_MSG_"+std::to_string(i/2)+"_END");
            list.push_back({role==-101?"user":role==-102?"assistant":"system",markers.back().c_str()});
            contents.push_back(text.substr(offset,end-offset));
            offset=end;
        }
        check(offset==text.size() && !list.empty(),"对话消息不完整");
        // Render trusted template delimiters separately. Never let a message
        // body supply role markers, even if it contains our placeholder text.
        const char *tmpl=a.llama_model_chat_template(model.get(),nullptr);
        std::string rendered;
        if(tmpl && *tmpl) {
            int size=a.llama_chat_apply_template(tmpl,list.data(),list.size(),true,nullptr,0);
            if(size>0 && size<=(4<<20)) {
                rendered.resize(size);
                if(a.llama_chat_apply_template(tmpl,list.data(),list.size(),true,rendered.data(),size)!=size)
                    rendered.clear();
            }
        }
        if(rendered.empty()) {
            for(auto &m:list) rendered+=std::string(m.role)+"\n"+m.content+"\n";
            rendered+="assistant\n";
        }
        std::vector<int> result;
        offset=0;
        for(size_t i=0;i<list.size();i++) {
            auto at=rendered.find(markers[i],offset);
            check(at!=std::string::npos,"llama.cpp 暂不支持此对话模板");
            append(result,std::string_view(rendered).substr(offset,at-offset),true);
            append(result,contents[i],false);
            offset=at+markers[i].size();
        }
        append(result,std::string_view(rendered).substr(offset),true);
        int bos=a.llama_vocab_bos(vocab);
        if(a.llama_vocab_get_add_bos(vocab) && bos>=0 && (result.empty() || result.front()!=bos))
            result.insert(result.begin(),bos);
        return result;
    }
    std::string_view piece(int id) {
        int n=a.llama_token_to_piece(vocab,id,decoded.data(),int(decoded.size()),0,true);
        if(n<0 && n>=-(2<<20)) {
            decoded.resize(-n);
            n=a.llama_token_to_piece(vocab,id,decoded.data(),int(decoded.size()),0,true);
        }
        check(n>=0 && size_t(n)<=decoded.size(),"llama.cpp 返回无效词元");
        return {decoded.data(),size_t(n)};
    }
    void step(std::span<const int> tokens,bool predict,Usage &usage) {
        a.llama_batch_ext_clear(batch.get());
        for(size_t i=0;i<tokens.size();i++) {
            int idx=a.llama_batch_ext_add_token(batch.get(),0,tokens[i]);
            const llama_pos pos=int(prefix.size()+i);
            check(idx>=0 && a.llama_batch_ext_set_pos(batch.get(),idx,&pos),"llama.cpp 输入批次无效");
        }
        if(predict) check(a.llama_batch_ext_set_output_logits(batch.get(),int(tokens.size()-1),true),
                         "llama.cpp 无法设置输出位置");
        int status=a.llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get());
        if(cancel.load(std::memory_order_relaxed)) throw Cancelled{};
        check(status==0,"llama.cpp 计算失败 "+std::to_string(status));
        if(predict) {
            auto scores=a.llama_get_logits_ith(ctx.get(),-1);
            check(scores,"llama.cpp 未返回预测结果");
            std::copy_n(scores,logits.size(),logits.data());
        }
        prefix.insert(prefix.end(),tokens.begin(),tokens.end());
        if(gpu) usage.gpuCalls++;
    }
#ifdef __ANDROID__
    void unload() {
        prefix.clear();
        batch.reset();ctx.reset();model.reset();
        vocab=nullptr;gpu=false;recurrent=false;
    }
    // A successful Vulkan pipeline creation says nothing about numerical
    // correctness on a particular mobile driver. Check both a full tile, a
    // partial tile and decode, using synthetic IDs (no actual conversation).
    std::array<Floats,3> calibration() {
        std::array<int,16> ids{};
        for(int i=0;i<16;i++) ids[i]=(73*i+19)%meta.vocab;
        Usage unused;
        std::array<Floats,3> result;
        for(size_t i=0;i<result.size();i++) {
            step(std::span(ids).first(i==0?16:i==1?9:1),true,unused);
            result[i]=logits;
        }
        clear();
        return result;
    }
    double compare(const std::array<Floats,3> &ref) {
        auto actual=calibration();
        double maximum=0;
        for(size_t j=0;j<ref.size();j++) {
            double error=0,norm=0;
            for(size_t i=0;i<ref[j].size();i++) {
                double x=ref[j][i],y=actual[j][i];
                if(!std::isfinite(x) || !std::isfinite(y)) return INFINITY;
                error+=(x-y)*(x-y);norm+=x*x;
            }
            if(norm<1e-9) return INFINITY;
            maximum=std::max(maximum,std::sqrt(error/norm));
        }
        return maximum;
    }
#endif
public:
    Local(int fd,const Options &o,int kind,int device):
        file(stream(fd)),opt(o),chat(kind),meta(scan(Mapped(fd,128*MiB))) {
        check(!o.cut && !o.suffix,"分层协同需要 StellaLink 引擎");
        check(o.context>=64 && o.context<=meta.context && o.threads>=1 && o.threads<=256 &&
              kind>=0 && kind<=10 && device>=0 && device<=3,"llama.cpp 运行参数无效");
        check(o.kvFd<0,"llama.cpp 目前使用内存或显存 KV，请关闭存储辅助 KV");
        check(o.memoryLimit>=256*MiB,"llama.cpp 可用内存不足");
        logits.resize(meta.vocab);
        opt.batch=std::min(o.context,128);
#ifdef __ANDROID__
        // Larger prefill dispatches have produced bad logits on Mali even
        // when single-token inference and small prompts were correct.
        if(device) opt.batch=16;
#endif
        std::string reason;
#ifndef _WIN32
        check(device==0 || device==3,"安卓 llama.cpp 可选择 Arm CPU 或 Vulkan");
#endif
        if(device) {
            for(bool useCuda:{true,false}) {
                if(useCuda && device==3) continue;
                size_t budget=0;
                auto dev=a.graphics(useCuda,budget);
                auto tag=std::string(useCuda?"CUDA":"Vulkan");
                if(!dev) {
                    if(device!=1 || !useCuda) reason+=tag+" 不可用 ";
                    continue;
                }
                if(o.gpuLimit) budget=std::min<uint64_t>(budget,o.gpuLimit);
                // Reserve compute buffers and leave room for KV alignment.
                size_t kv=meta.kv*((o.context+255ull)&~255ull);
#ifdef _WIN32
                size_t overhead=std::max<size_t>(256*MiB,meta.size/32);
                int layers=0;
                if(budget>=meta.size+kv+overhead) layers=meta.layers+1;
                else if(budget>overhead) {
                    size_t perLayer=(meta.size+kv)/meta.layers;
                    layers=int(std::min<size_t>(meta.layers,(budget-overhead)/std::max<size_t>(perLayer,1)));
                }
                if(!layers) {reason+=tag+" 显存预算不足 ";continue;}
                if(kv*(meta.layers-std::min(layers,meta.layers))/meta.layers+256*MiB>o.memoryLimit) {
                    reason+="主机 KV 内存不足 ";continue;
                }
#else
                // Android's GPU allocations share the system RAM limit. Keep
                // space for shader compilation, staging and the largest layer.
                budget=std::min<size_t>(budget,o.memoryLimit);
                const size_t overhead=640*MiB+meta.largest;
                if(meta.size>budget || kv+overhead>budget-meta.size) {
                    reason+="Vulkan 共享内存预算不足 ";continue;
                }
                int layers=meta.layers+1;
                // Release the CPU session first. Mobile GPUs share RAM.
                check(start(nullptr,0),"llama.cpp 无法建立 CPU 校验基准");
                auto reference=calibration();
                unload();
#endif
                if(!start(dev,layers)) {reason+=tag+" 无法加载模型 ";continue;}
                label=tag+" · llama.cpp · "+a.ggml_backend_dev_description(dev)+" · "+
                    (layers>meta.layers?"全层卸载":std::to_string(layers)+" 层 + CPU");
#ifdef __ANDROID__
                double error=INFINITY;
                try {error=compare(reference);} catch(const std::runtime_error &) {}
                if(!(error<0.15)) {
                    reason+="Vulkan 数值校验未通过 ";
                    unload();continue;
                }
                label+=" · 校验误差 "+std::to_string(error);
#endif
                break;
            }
        }
        if(!ctx) {
            opt.batch=std::min(o.context,128);
            check(meta.kv*((opt.context+255ull)&~255ull)+256*MiB<=opt.memoryLimit,
                  "llama.cpp KV 内存不足，请缩短上下文或使用 StellaLink 存储辅助");
            check(start(nullptr,0),"llama.cpp 未能加载模型，请检查模型格式和内存");
            label="CPU · llama.cpp · "+a.cpuName;
        }
        if(!reason.empty()) label+=" (回退原因 "+reason+")";
        decoded.resize(128);
        if(chat!=int(Chat::Plain)) {
            for(int i=0;i<2;i++) {
                if(chat==int(Chat::Inst) || chat==int(Chat::Zephyr)) break;
                std::vector<int> ids;
                append(ids,marker(chat,i),true);
                if(ids.size()==1 && (i==0 || chat!=int(Chat::Llama3))) extraStops.insert(ids[0]);
            }
        }
    }
    std::vector<int> encode(Bytes bytes,std::span<const int> cuts) const override {
        auto text=std::string_view(reinterpret_cast<const char*>(bytes.data()),bytes.size());
        if(!cuts.empty() && cuts.front()<=-101) return messages(text,cuts);
        std::vector<int> result;
        size_t start=0,end=0;
        auto flush=[&] {
            append(result,text.substr(start,end-start),false);
            start=end;
        };
        for(int c:cuts) {
            if(c>0) {
                check(size_t(c)>end && size_t(c)<=text.size(),"分词位置无效");
                end=c;
            } else {
                flush();
                check(c>=-8 && c<0,"模板标记越界");
                if(c==-5 || c==-6) {
                    auto id=c==-5?a.llama_vocab_bos(vocab):a.llama_vocab_eos(vocab);
                    check(id>=0,"llama.cpp 词表缺少起止标记");
                    result.push_back(id);
                } else append(result,marker(chat,-c-1),true);
            }
        }
        check(end==text.size(),"分词输入不完整");
        flush();
        return result;
    }
    Usage generate(const std::vector<int> &prompt,int limit,float temp,uint32_t seed,
                   const Stream &emit,float topP) override {
        auto mem=a.llama_get_memory(ctx.get());
        size_t keep=0;
        while(keep<prefix.size() && keep+1<prompt.size() && prefix[keep]==prompt[keep]) keep++;
        if(!mem || (keep<prefix.size() &&
            (recurrent || !a.llama_memory_seq_rm(mem,0,int(keep),-1)))) clear();
        Usage u;
        try {
            auto done=generateTokens(opt,[&](int id){return a.llama_vocab_is_eog(vocab,id) || extraStops.contains(id);},
                [&](int id){return piece(id);},prefix,logits,cancel,prompt,limit,temp,seed,emit,
                [&](auto ids,bool predict,Usage &stats){step(ids,predict,stats);},u,topP);
            if(done.cancelled) clear();
            return done;
        } catch(...) {clear();throw;}
    }
    std::string backend() const override {return label;}
    void clear() override {
        if(auto mem=a.llama_get_memory(ctx.get())) a.llama_memory_clear(mem,true);
        prefix.clear();
    }
};
} // namespace

std::array<int64_t,21> Metadata::fields() const {
    return {int64_t(size),int64_t(size),context,int64_t(kv),layers,dim,experts,used,0,quant,vocab,
            int64_t(std::min<size_t>(largest,512*MiB)),Architecture,int(thinking?Chat::Qwen:Chat::Plain),
            int(Split::Spm),0,quant,0,0,layers,-1};
}
Metadata inspect(int fd) {
    auto meta=scan(Mapped(fd,128*MiB));
    auto &a=Api::get();
    auto input=stream(fd);
    auto params=a.llama_model_default_params();
    // Ask the loader to check all required tensor names and shapes without
    // reading the model payload or allocating the real weights / KV cache.
    ggml_backend_dev_t cpuOnly[]={nullptr};
    params.devices=cpuOnly;
    // The upstream no_alloc planner must not use AUTO (mmap): a mapped
    // host buffer requires an actual allocation in llama-model.cpp.
    params.load_mode=LLAMA_LOAD_MODE_NONE;
    params.no_alloc=true;
    params.use_extra_bufts=false;
    params.vocab_only=false;
    params.n_gpu_layers=0;
    params.progress_callback=[](float,void *){return true;};
    Model model(a.llama_model_load_from_file_ptr(input.get(),params),a.llama_model_free);
    validate(a,model.get(),meta);
    return meta;
}
std::unique_ptr<Session> open(int fd,const Options &opt,int chat,int device) {
    return std::make_unique<Local>(fd,opt,chat,device);
}
} // namespace stella::compat
