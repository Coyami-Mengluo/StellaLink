#include "reader.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <unordered_set>

namespace stella {
void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

#ifndef _WIN32
Mapped::Mapped(int source,size_t maximumMapping) {
    static_assert(sizeof(size_t)==8 && std::endian::native==std::endian::little);
    struct stat st{};
    check(fstat(source, &st)==0 && S_ISREG(st.st_mode) && st.st_size>=32,
          "请选择已保存到手机、可随机读取的 GGUF 文件");
    size=st.st_size;
    check(size<=(1ull<<40), "文件超过 1 TiB");
    fd=fcntl(source, F_DUPFD_CLOEXEC, 0);
    check(fd>=0,"无法保留文件，请重新导入");
    mappedSize=std::min(size,maximumMapping);
    void *p=mmap(nullptr,mappedSize,PROT_READ,MAP_PRIVATE,fd,0);
    if (p==MAP_FAILED) {
        close(fd); fd=-1;
        throw std::runtime_error("该文件位置不支持内存映射，请将模型放到本机存储后再试");
    }
    base=static_cast<byte*>(p);
}
Mapped::~Mapped() {
    if (fd>=0 && base) munmap(const_cast<byte*>(base),mappedSize);
    if (fd>=0) close(fd);
}
void Mapped::read(const byte *address,size_t length,byte *to) const {
    readAt(address-base,length,to);
}
void Mapped::readAt(uint64_t offset,size_t length,byte *to) const {
    check(offset<=size && length<=size-offset,"读取的权重范围无效");
    while(length) {
        ssize_t n=pread(fd,to,length,off_t(offset));
        if(n<0 && errno==EINTR) continue;
        check(n>0,"无法读取专家权重，请检查文件是否仍在原处");
        to+=n; offset+=n; length-=n;
    }
}
void Mapped::discard(const byte *address,size_t length) const {
    // Drop only complete pages. A view over a provider FD may reject this hint.
    static const size_t page=sysconf(_SC_PAGESIZE);
    size_t b=(size_t(address-base)+page-1)/page*page;
    size_t e=(size_t(address-base)+length)/page*page;
    if(e>b) posix_fadvise(fd,off_t(b),off_t(e-b),POSIX_FADV_DONTNEED);
}
void Mapped::dropPages(const byte *address,size_t length) const {
    static const size_t page=sysconf(_SC_PAGESIZE);
    size_t skip=reinterpret_cast<size_t>(address)%page;
    if(length>=page) madvise(const_cast<byte*>(address)-skip,length+skip,MADV_DONTNEED);
}
#endif
Mapped::Mapped(Bytes prefix,uint64_t total):base(prefix.data()),size(total),mappedSize(prefix.size()) {
    check(mappedSize>=24 && mappedSize<=size && size<=(1ull<<40),"GGUF 预览长度异常");
}
size_t rowBytes(uint32_t t,int d) {
    const auto *f=format(t);
    if(!f) throw std::runtime_error("未适配的 GGUF 张量类型 "+std::to_string(t)+"，请查看此架构的其他量化版本");
    check(d>0 && d%f->width==0,"量化行没有按块对齐");
    return size_t(d/f->width)*f->bytes;
}
Weights::Weights(int fd,bool readVocab):file(fd) {parse(readVocab);}
Weights::Weights(Bytes prefix,size_t total):file(prefix,total) {parse(true);}
void Weights::parse(bool readVocab) {
    Reader r(file);
    check(r.num<uint32_t>()==0x46554747,"文件不是 GGUF 格式");
    uint32_t version=r.num<uint32_t>();
    check(version==3 || version==2,"仅支持 GGUF v2 / v3");
    auto nt=r.num<uint64_t>(), nk=r.num<uint64_t>();
    check(nt>0 && nt<=65536 && nk>0 && nk<=16384,"模型索引数量异常");
    std::unordered_map<std::string,double> values;
    std::unordered_map<std::string,std::string> stringValues;
    std::unordered_set<std::string> seen,markers;
    uint64_t scoreCount=0,typeCount=0,mergeCount=0;
    for(size_t i=0;i<nk;i++) {
        std::string key=r.str(512);
        check(seen.insert(key).second,"GGUF 元数据重复");
        auto t=r.num<uint32_t>();
        if(t==8) stringValues[key]=r.str();
        else if(t==9) {
            auto kind=r.num<uint32_t>(); auto n=r.num<uint64_t>();
            check(n<=1048576,"GGUF 数组过大");
            bool tokens=key=="tokenizer.ggml.tokens";
            if(tokens || key=="tokenizer.ggml.merges") {
                check(n>0 && n<=524288 && kind==8,"词表不完整");
                if(tokens) vocabSize=int(n); else mergeCount=n;
                if(readVocab || tokens) {
                    auto &dst=tokens?vocab.tokens:vocab.merges;
                    if(readVocab) dst.reserve(n);
                    for(size_t j=0;j<n;j++) {
                        auto item=r.str(8192);
                        if(tokens && item.size()<=64 && item.starts_with('<') && item.ends_with('>'))
                            markers.insert(item);
                        if(readVocab) dst.push_back(std::move(item));
                    }
                    continue;
                }
            } else if(key=="tokenizer.ggml.scores") {
                check(kind==6 && n<=524288,"词表分数格式无效");
                scoreCount=n;
                if(readVocab) {
                    vocab.scores.resize(n);
                    std::memcpy(vocab.scores.data(),r.take(n*4),n*4);
                    for(auto score:vocab.scores) check(std::isfinite(score),"词表分数无效");
                    continue;
                }
            } else if(key=="tokenizer.ggml.token_type") {
                check(n<=524288 && (kind==4 || kind==5),"词表类型无效");
                typeCount=n;
                if(readVocab) {
                    vocab.kinds.resize(n);
                    std::memcpy(vocab.kinds.data(),r.take(n*4),n*4);
                    continue;
                }
            } else if(key.ends_with(".attention.sliding_window_pattern")) {
                check(n<=256 && (kind==7 || kind==4 || kind==5),"滑动窗口布局无效");
                for(size_t j=0;j<n;j++) localLayers.push_back(r.scalar(kind)!=0);
                continue;
            }
            r.skipArray(kind,n);
        } else values[key]=r.scalar(t);
    }
    arch=stringValues["general.architecture"];
    const std::string_view families[]={"qwen3","qwen3moe","deepseek41","qwen2","qwen2moe","llama",
                                       "gemma","gemma2","gemma3","phi3","qwen35","qwen35moe"};
    auto found=std::find(std::begin(families),std::end(families),arch);
    auto safe=[](const std::string &k) {
        if(k.empty() || k.size()>64 || k.find_first_not_of(
                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_.-")!=k.npos) return std::string("未知");
        return k;
    };
    check(found!=std::end(families),"尚未适配 "+safe(arch)+" 架构，请选择其他文本模型");
    check(arch!="deepseek41","DeepSeek V4.1 目前仅适配 Flash 1214 的 UD-IQ1_S 单文件文本布局");
    archId=int(found-std::begin(families));
    check(values["split.count"]<=1,"请导入合并后的单个 GGUF");
    check(!values.contains(arch+".pooling_type") &&
          (!values.contains(arch+".attention.causal") || values[arch+".attention.causal"]!=0),
          "这是嵌入或非因果模型，不能用于生成对话");
    const bool gemma=arch.starts_with("gemma");
    const bool qwen=arch.starts_with("qwen");
    const bool hybrid=arch.starts_with("qwen35");
    const bool phi=arch=="phi3";
    const bool llama=arch=="llama";
    const std::string &tok=stringValues["tokenizer.ggml.model"];
    const std::string &pre=stringValues["tokenizer.ggml.pre"];
    const std::string &tmpl=stringValues["tokenizer.chat_template"];
    check(vocabSize>=256 && (!typeCount || typeCount==uint64_t(vocabSize)),"词表缺失或长度不一致");
    if(tok=="gpt2") {
        check(mergeCount>0,"缺少 BPE 词表合并规则");
        if(pre=="qwen2" || pre=="qwen35" || pre=="deepseek-r1-qwen") vocab.split=Split::Qwen;
        else if(pre=="llama-bpe" || pre=="llama3" || pre=="llama-v3") vocab.split=Split::Llama;
        else if(pre=="smollm") vocab.split=Split::Smol;
        else if(pre=="default" || pre=="gpt2" || pre.empty()) vocab.split=Split::Gpt;
        else throw std::runtime_error("尚未适配 "+safe(pre)+" 预分词规则");
    } else if(tok=="llama" || tok=="gemma") {
        check(scoreCount==uint64_t(vocabSize),"SentencePiece 缺少词表分数");
        vocab.split=Split::Spm;
    } else throw std::runtime_error("尚未适配 "+safe(tok)+" 分词器");
    name=stringValues["general.name"].substr(0,120);
    if(name.empty()) name=arch;
    auto has=[&](auto token){return markers.contains(token);};
    if(has("<｜User｜>") && has("<｜Assistant｜>")) vocab.chat=Chat::Distill;
    else if(has("<|im_start|>") && has("<|im_end|>")) {
        bool toggle=arch.starts_with("qwen3") && has("<think>") && has("</think>") &&
                    (tmpl.empty() || tmpl.find("enable_thinking")!=tmpl.npos);
        vocab.chat=toggle?Chat::Qwen:Chat::ChatML;
    } else if(has("<|start_header_id|>") && has("<|eot_id|>")) vocab.chat=Chat::Llama3;
    else if(has("<start_of_turn>") && has("<end_of_turn>")) vocab.chat=Chat::Gemma;
    else if(has("<|user|>") && has("<|end|>")) vocab.chat=Chat::Phi;
    else if(tmpl.find("<|user|>")!=tmpl.npos || name.find("tinyllama")!=name.npos) vocab.chat=Chat::Zephyr;
    else if(tmpl.find("[INST]")!=tmpl.npos || (llama && vocab.split==Split::Spm && tmpl.empty())) vocab.chat=Chat::Inst;
    else vocab.chat=Chat::Plain;
    auto get=[&](const std::string &key,int lo,int hi,int fallback=-1) {
        auto it=values.find(key);
        double v=it==values.end()?fallback:it->second;
        check(v>=lo && v<=hi && v==std::floor(v),"模型参数异常 "+key);
        return int(v);
    };
    vocab.eos=get("tokenizer.ggml.eos_token_id",0,vocabSize-1);
    vocab.bos=get("tokenizer.ggml.bos_token_id",-1,vocabSize-1,-1);
    vocab.unknown=get("tokenizer.ggml.unknown_token_id",-1,vocabSize-1,-1);
    vocab.addBos=get("tokenizer.ggml.add_bos_token",0,1,!qwen && vocab.bos>=0);
    vocab.spacePrefix=get("tokenizer.ggml.add_space_prefix",0,1,vocab.split==Split::Spm && !gemma);
    check(!vocab.addBos || vocab.bos>=0,"词表缺少起始标记");
    std::string p=arch+".";
    auto number=[&](std::string key,float fallback) {
        return values.contains(p+key)?float(values.at(p+key)):fallback;
    };
    dim=get(p+"embedding_length",128,16384);
    layers=get(p+"block_count",1,256);
    context=get(p+"context_length",64,16777216);
    heads=get(p+"attention.head_count",1,256);
    kvHeads=get(p+"attention.head_count_kv",1,heads,heads);
    head=get(p+"attention.key_length",16,512,dim/heads);
    rot=get(p+"rope.dimension_count",2,head,head);
    check(head%2==0 && rot%2==0 && heads%kvHeads==0 && head==get(p+"attention.value_length",1,512,head),
          "注意力头配置不受支持");
    const bool moe=arch.ends_with("moe") || (llama && values[p+"expert_count"]>0);
    if(moe) {
        experts=get(p+"expert_count",2,512);
        used=get(p+"expert_used_count",1,std::min(experts,32));
        int ff=get(p+"feed_forward_length",0,131072,0);
        hidden=get(p+"expert_feed_forward_length",32,65536,arch=="qwen2moe"?ff/used:ff);
        if(arch=="qwen2moe" || hybrid) {
            sharedHidden=get(p+"expert_shared_feed_forward_length",32,131072,ff);
            renormalize=get(p+"expert_weights_norm",0,1,arch!="qwen2moe");
        } else check(values[p+"expert_shared_count"]==0,"此架构暂不支持共享专家");
    } else hidden=get(p+"feed_forward_length",32,131072);
    if(hybrid) {
        interval=get(p+"full_attention_interval",1,layers,4);
        stateDim=get(p+"ssm.state_size",16,512);
        convWidth=get(p+"ssm.conv_kernel",2,16);
        keyGroups=get(p+"ssm.group_count",1,256);
        valueGroups=get(p+"ssm.time_step_rank",1,256);
        check(valueGroups%keyGroups==0 && stateDim%8==0 && channels()<=65536 &&
              inner()==get(p+"ssm.inner_size",32,32768),"不支持此线性注意力的分组或卷积尺寸");
        stateBytes=uint64_t(layers-layers/interval)*4*(uint64_t(inner())*stateDim+channels()*(convWidth-1));
        check(stateBytes<=size_t(1)<<30,"线性注意力的常驻状态超出 1 GiB");
    }
    epsilon=number("attention.layer_norm_rms_epsilon",0);
    theta=number("rope.freq_base",10000);
    localTheta=number("rope.freq_base_swa",arch=="gemma3"?10000:theta);
    check(epsilon>0 && epsilon<.1f && theta>=100 && theta<=1e10f && localTheta>=100 && localTheta<=1e10f,
          "缺少或不支持的归一化与旋转参数");
    interleaved=llama;
    gelu=gemma;
    embedScale=gemma?std::sqrt(float(dim)):1.f;
    auto &scaling=stringValues[p+"rope.scaling.type"];
    if(scaling=="linear") {
        float factor=number("rope.scaling.factor",1);
        check(factor>0 && factor<=65536,"RoPE 缩放参数无效");
        ropeScale=1/factor;
    } else check(scaling.empty() || scaling=="none" || (llama && scaling=="llama3"),
                 "尚未适配 "+safe(scaling)+" 旋转位置编码");
    if(values.contains(p+"attention.sliding_window") || arch=="gemma2") {
        window=get(p+"attention.sliding_window",0,16777216,4096);
        period=get(p+"attention.sliding_window_pattern",1,256,arch=="gemma3"?6:arch=="gemma2"?2:1);
        check(localLayers.empty() || int(localLayers.size())==layers,"滑动窗口层数错误");
    }
    int variance=gemma && (layers==46 || layers==62)?dim/heads:head;
    attentionScale=number("attention.scale",1/std::sqrt(float(variance)));
    attCap=number("attn_logit_softcapping",arch=="gemma2"?50:0);
    logitsCap=number("final_logit_softcapping",arch=="gemma2"?30:0);
    check(attentionScale>0 && attentionScale<100 && attCap>=0 && attCap<=1e5 && logitsCap>=0 && logitsCap<=1e5,
          "注意力缩放参数无效");
    check(dim%32==0 && hidden%32==0 && qDim()%32==0 && qDim()<=32768,"模型维度不受支持");
    denseEligible=!experts && head%32==0 && head<=256 && heads<=32 &&
                  (!hybrid || (stateDim==128 && inner()%32==0)) && (!interleaved || rot==head);
    int align=get("general.alignment",8,65536,32);
    check((align&(align-1))==0,"无效的 GGUF 对齐");
    std::unordered_map<std::string,Tensor> table;
    std::vector<std::pair<size_t,Tensor*>> ranges;
    for(size_t i=0;i<nt;i++) {
        auto key=r.str(256);
        auto rank=r.num<uint32_t>();
        check(rank>0 && rank<=3,"张量维度不受支持");
        int d[]={1,1,1};
        for(uint32_t j=0;j<rank;j++) {
            uint64_t n=r.num<uint64_t>();
            check(n>=1 && n<=(j<2?1048576u:512u),"张量形状越界");
            d[j]=int(n);
        }
        uint32_t type=r.num<uint32_t>();
        uint64_t loc=r.num<uint64_t>();
        check(loc%align==0 && loc<file.size,"权重偏移无效");
        auto [entry,ok]=table.emplace(key,Tensor{nullptr,type,d[0],d[1],d[2],rowBytes(type,d[0])});
        check(ok,"权重名称重复");
        ranges.emplace_back(loc,&entry->second);
    }
    size_t start=(r.offset(file)+align-1)/align*align;
    std::sort(ranges.begin(),ranges.end(),[](auto &a,auto &b){return a.first<b.first;});
    size_t last=start;
    std::unordered_map<uint32_t,uint64_t> counts;
    for(auto [offset,t]:ranges) {
        size_t at=start+offset;
        check(at>=last && at<=file.size && t->bytes()<=file.size-at,"模型文件缺损或权重区间重叠");
        if(file.fd>=0) t->data=file.base+at;
        // Use parameter count, not the first projection's (often higher) precision.
        counts[t->type]+=uint64_t(t->cols)*t->rows*t->planes;
        typeMask|=1ull<<(t->type==PTQ1_0?63:t->type);
        last=at+t->bytes();
        if(t->planes==1) always+=t->bytes();
    }
    for(const auto &f:formats)
        if(counts[f.id]>counts[dominant]) dominant=f.id;
    auto take=[&](const std::string &key,int columns,int rows=1,int planes=1) {
        auto it=table.find(key);
        check(it!=table.end(),"模型缺少 "+key);
        auto t=it->second;
        check(t.cols==columns && t.rows==rows && t.planes==planes &&
              (rows!=1 || t.type==F32),"权重形状或精度不匹配 "+key);
        if(t.rows>1 && !denseMatrix(t) && !(hybrid && key.ends_with(".ssm_conv1d.weight")))
            denseEligible=false;
        table.erase(it);
        return t;
    };
    auto weight=[&](const std::string &key,int columns,int rows=1,int planes=1) {
        return take(key+".weight",columns,rows,planes);
    };
    // Projecting a contiguous set of rows separately is equivalent to a
    // fused matrix. It requires no copy, including for mmap/streaming.
    auto slice=[](Tensor m,int start,int rows) {
        check(start>=0 && rows>0 && start<=m.rows-rows && m.planes==1,"融合权重行越界");
        if(m.data) m.data+=size_t(start)*m.stride;
        m.rows=rows;
        return m;
    };
    embed=weight("token_embd",dim,vocabSize);
    norm=weight("output_norm",dim);
    output=table.contains("output.weight")?weight("output",dim,vocabSize):embed;
    if(table.contains("rope_freqs.weight")) {
        frequencies=weight("rope_freqs",rot/2);
    }
    check(scaling!="llama3" || frequencies.planes,"缺少 Llama 3 的 RoPE 频率表");
    blocks.resize(layers);
    for(int i=0;i<layers;i++) {
        auto &l=blocks[i];
        auto b="blk."+std::to_string(i)+".";
        l.attNorm=weight(b+"attn_norm",dim);
        if(hybrid && (i+1)%interval!=0) {
            auto &a=l.linear;
            if(table.contains(b+"attn_qkv_gate.weight")) {
                auto fused=weight(b+"attn_qkv_gate",dim,channels()+inner());
                a.qkv=slice(fused,0,channels());
                a.z=slice(fused,channels(),inner());
            } else {
                a.qkv=weight(b+"attn_qkv",dim,channels());
                a.z=weight(b+"attn_gate",dim,inner());
            }
            a.conv=weight(b+"ssm_conv1d",convWidth,channels());
            check(a.conv.type==F32,"卷积核需要 FP32");
            a.dt=take(b+"ssm_dt.bias",valueGroups);
            a.a=take(b+"ssm_a",valueGroups);
            if(table.contains(b+"ssm_beta_alpha.weight")) {
                auto fused=weight(b+"ssm_beta_alpha",dim,valueGroups*2);
                a.beta=slice(fused,0,valueGroups);
                a.alpha=slice(fused,valueGroups,valueGroups);
            } else {
                a.alpha=weight(b+"ssm_alpha",dim,valueGroups);
                a.beta=weight(b+"ssm_beta",dim,valueGroups);
            }
            a.norm=weight(b+"ssm_norm",stateDim);
            a.out=weight(b+"ssm_out",inner(),dim);
        } else {
            l.kvIndex=kvLayers++;
            const int qRows=qDim()*(hybrid?2:1);
            if(table.contains(b+"attn_qkv.weight")) {
                auto fused=weight(b+"attn_qkv",dim,qRows+2*kvDim());
                l.q=slice(fused,0,qRows);l.k=slice(fused,qRows,kvDim());
                l.v=slice(fused,qRows+kvDim(),kvDim());
            } else {
                l.q=weight(b+"attn_q",dim,qRows);
                l.k=weight(b+"attn_k",dim,kvDim());
                l.v=weight(b+"attn_v",dim,kvDim());
            }
            l.out=weight(b+"attn_output",qDim(),dim);
            if(arch.starts_with("qwen3") || arch=="gemma3" || table.contains(b+"attn_q_norm.weight")) {
                l.qNorm=weight(b+"attn_q_norm",head);
                l.kNorm=weight(b+"attn_k_norm",head);
            }
            auto bias=[&](const char *suffix,int n) {
                auto key=b+suffix+".bias";
                if(!table.contains(key)) return Tensor{};
                return take(key,n);
            };
            l.qBias=bias("attn_q",qRows);l.kBias=bias("attn_k",kvDim());
            l.vBias=bias("attn_v",kvDim());l.outBias=bias("attn_output",dim);
            if(arch.starts_with("qwen2"))
                check(l.qBias.planes==l.kBias.planes && l.kBias.planes==l.vBias.planes,"Qwen2 注意力偏置不完整");
        }
        l.ffnNorm=weight(b+(hybrid?"post_attention_norm":"ffn_norm"),dim);
        if(arch=="gemma2" || arch=="gemma3") {
            l.postAtt=weight(b+"post_attention_norm",dim);
            l.postFfn=weight(b+"post_ffw_norm",dim);
        }
        std::string suffix=experts?"_exps":"";
        if(phi && !table.contains(b+"ffn_gate.weight")) {
            auto fused=weight(b+"ffn_up",dim,2*hidden);
            l.gate=slice(fused,0,hidden);l.up=slice(fused,hidden,hidden);
        } else {
            l.gate=weight(b+"ffn_gate"+suffix,dim,hidden,std::max(1,experts));
            l.up=weight(b+"ffn_up"+suffix,dim,hidden,std::max(1,experts));
        }
        l.down=weight(b+"ffn_down"+suffix,hidden,dim,std::max(1,experts));
        if(experts) {
            l.router=weight(b+"ffn_gate_inp",dim,experts);
            maxExpert=std::max(maxExpert,l.expertBytes());
            if(sharedHidden) {
                l.sharedRouter=weight(b+"ffn_gate_inp_shexp",dim);
                l.sharedGate=weight(b+"ffn_gate_shexp",dim,sharedHidden);
                l.sharedUp=weight(b+"ffn_up_shexp",dim,sharedHidden);
                l.sharedDown=weight(b+"ffn_down_shexp",sharedHidden,dim);
            }
        }
    }
    if(!table.empty()) throw std::runtime_error("此变体还含有未适配的张量 "+safe(table.begin()->first));
    layerBudget=output.bytes();
    for(const auto &layer:blocks) {
        size_t working=0;
        layer.shared([&](const Tensor &t){working+=t.bytes();});
        layerBudget=std::max(layerBudget,working);
    }
}
std::string Weights::quant() const {return typeName(dominant);}
}  // namespace stella
