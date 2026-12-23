#include "deep.h"
#include "deep_layout.h"
#include "reader.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <sys/mman.h>
#include <unistd.h>

namespace stella::deep {
View::View(const Matrix &m) {
    static const size_t page=sysconf(_SC_PAGESIZE);
    size_t skip=m.offset%page;
    length=m.tensor.bytes()+skip;
    start=mmap(nullptr,length,PROT_READ,MAP_PRIVATE,m.file->fd,off_t(m.offset-skip));
    check(start!=MAP_FAILED,"无法映射共享矩阵，请检查手机内存与存储位置");
    data=static_cast<const byte*>(start)+skip;
}
View::~View() {munmap(start,length);}
void View::release() const {
    // Only drop this process's PTEs. Leave page-cache reclaim to Android.
    if(length>=256*1024) madvise(start,length,MADV_DONTNEED);
}
namespace {
struct Header {std::string name; Tensor t; uint64_t offset;};
const std::unordered_map<std::string,size_t> ArraySizes={
    {"ple.layers",2},{"ple.layer_multipliers",8},{"ple.head_offsets",48},
    {"ple.head_vocab_sizes",48},{"engram.token_map",V},{"attention.kv_source_layers",4},
    {"attention.compress_ratios",43},{"attention.indexer.source_layers",8}
};
}
void Archive::parse(int index,Open mode) {
    auto &f=*files[index];
    bool firstOnly=mode==Open::FirstLayer;
    bool single=!firstOnly && mode!=Open::AttentionProbe;
    bool preview=mode==Open::IndexPreview;
    const uint64_t expected=preview?DataBytes+f.size:single?f.size:Sizes[index];
    if(single) check(expected>=DataBytes && expected<=DataBytes+(8ull<<20),"需要已合并的完整 1214 UD-IQ1_S 文件");
    else check(firstOnly && index==1?(f.size>=LayerEnd && f.size<=expected):f.size==expected,"测试分片不完整");
    fileBytes+=f.size;
    Reader r(f);
    check(r.num<uint32_t>()==0x46554747 && r.num<uint32_t>()==3,"请选择 GGUF v3 分片");
    auto nt=r.num<uint64_t>(),nk=r.num<uint64_t>();
    check(nt==(single?TensorCount:uint64_t(Counts[index])) && nk>0 && nk<=2048,"GGUF 张量数量不符");
    std::unordered_map<std::string,double> vals;
    std::unordered_map<std::string,std::string> strings;
    std::set<std::string> seen;
    for(size_t i=0;i<nk;i++) {
        auto key=r.str(512);
        check(seen.insert(key).second,"GGUF 元数据重复");
        auto type=r.num<uint32_t>();
        if(type==8) strings[key]=r.str();
        else if(type==9) {
            auto kind=r.num<uint32_t>(); auto count=r.num<uint64_t>();
            check(count<=1048576,"元数据数组越界");
            auto name=key.starts_with("deepseek41.")?key.substr(11):"";
            if(!index && ArraySizes.contains(name)) {
                check(count==ArraySizes.at(name) && (kind==10 || kind==4 || kind==5),"模型索引参数类型无效");
                auto &a=arrays[name]; a.resize(count);
                for(auto &v:a) v=kind==10?r.num<uint64_t>():r.num<uint32_t>();
            } else if(!index && (name=="swiglu_clamp_exp" || name=="swiglu_clamp_shexp")) {
                check(count==Blocks && kind==6,"激活截断参数不完整");
                auto &a=name=="swiglu_clamp_exp"?clamps:sharedClamps;
                a.resize(count);
                for(auto &v:a) {
                    v=r.num<float>();
                    check(v>=0 && v<=1000,"激活参数异常");
                }
            } else if(!index && (key=="tokenizer.ggml.tokens" || key=="tokenizer.ggml.merges")) {
                bool tokens=key=="tokenizer.ggml.tokens";
                check(count==(tokens?V:127741) && kind==8,"DeepSeek 词表不符");
                auto &dst=tokens?vocab.tokens:vocab.merges;
                dst.reserve(count);
                for(size_t j=0;j<count;j++) dst.push_back(r.str(8192));
            } else r.skipArray(kind,count);
        } else vals[key]=r.scalar(type);
    }
    if(single) check(vals["split.count"]<=1 && vals["split.no"]==0,"请导入已合并的单个 GGUF 文件");
    else check(vals.contains("split.no") && vals["split.no"]==index && vals["split.count"]==5 &&
               vals["split.tensors.count"]==TensorCount,"DeepSeek 分片不完整或顺序错误");
    check(!vals.contains("general.alignment") || vals["general.alignment"]==32,"分片对齐要求异常");
    if(!index) {
        check(strings["general.architecture"]=="deepseek41" && strings["general.name"]=="DeepSeek-V4.1-Flash-1214" &&
              strings["tokenizer.ggml.pre"]=="joyai-llm" && vals["tokenizer.ggml.eos_token_id"]==1 &&
              vals["tokenizer.ggml.bos_token_id"]==0 && seen.contains("tokenizer.ggml.tokens") &&
              seen.contains("tokenizer.ggml.merges"),"需要 DeepSeek-V4.1-Flash-1214 文本模型");
        vocab.eos=1;vocab.bos=0;vocab.chat=Chat::Deep;vocab.split=Split::Deep;
        for(auto &[key,v]:std::unordered_map<std::string,double>{
            {"block_count",Blocks},{"embedding_length",D},{"attention.head_count",Heads},
            {"attention.key_length",Head},{"attention.head_count_kv",1},{"attention.q_lora_rank",1280},
            {"attention.output_lora_rank",1024},{"attention.output_group_count",8},
            {"attention.sliding_window",Window},{"attention.indexer.top_k",TopK},{"expert_count",N},
            {"context_length",Limit},{"attention.indexer.head_count",IndexHeads},
            {"attention.indexer.key_length",IndexDim},{"attention.indexer.candidate_source_layer",20},
            {"attention.indexer.candidate_top_k_blocks",CandidateBlocks},
            {"attention.indexer.candidate_block_size",CandidateSize},
            {"expert_used_count",K},{"expert_feed_forward_length",M},{"expert_weights_scale",1.5},
            {"hyper_connection.count",H},{"hyper_connection.sinkhorn_iterations",20},
            {"rope.dimension_count",64},{"rope.freq_base",10000},{"attention.compress_rope_freq_base",160000},
            {"ple.ngram_size",4},{"ple.heads_per_ngram",8},{"engram.pad_token_id",2}}) {
            check(vals["deepseek41."+key]==v,"不支持的 DeepSeek 参数 "+key);
        }
        check(arrays.size()==ArraySizes.size() && clamps.size()==Blocks && sharedClamps.size()==Blocks,
              "模型缺少压缩或 Engram 参数");
    }
    std::vector<Header> headers(nt);
    for(auto &e:headers) {
        e.name=r.str(256);
        auto rank=r.num<uint32_t>();
        check(rank>=1 && rank<=3,"不支持的 DeepSeek 张量维度");
        int dims[]={1,1,1};
        for(size_t j=0;j<rank;j++) {
            auto n=r.num<uint64_t>();
            check(n && n<=1000000000,"DeepSeek 张量维度越界");dims[j]=int(n);
        }
        auto type=r.num<uint32_t>();
        size_t stride=rowBytes(type,dims[0]);
        check(stride<=expected/dims[1]/dims[2],"张量超过文件长度");
        e.t={nullptr,type,dims[0],dims[1],dims[2],stride};
        e.offset=r.num<uint64_t>();
    }
    auto start=(r.offset(f)+31)/32*32;
    std::sort(headers.begin(),headers.end(),[](auto &a,auto &b){return a.offset<b.offset;});
    uint64_t next=0;
    for(auto &e:headers) {
        auto &t=e.t;
        check(e.offset==next && start+next+t.bytes()<=expected,"模型索引不连续或越界");
        next+=(t.bytes()+31)/32*32;
        if(firstOnly && start+e.offset+t.bytes()>LayerEnd) continue;
        check(preview || start+e.offset+t.bytes()<=f.size,"模型文件未下载完成");
        check(tensors.emplace(e.name,Matrix{&f,t,start+e.offset}).second,"分片张量名重复");
    }
    check(!nt || start+next==expected,"模型文件末尾不完整");
    if(single) check(next==DataBytes,"权重数据长度不符");
}
Archive::Archive(std::span<const int> fds,Open mode) {
    const bool firstOnly=mode==Open::FirstLayer;
    const bool attentionProbe=mode==Open::AttentionProbe;
    check(fds.size()==size_t(attentionProbe?4:firstOnly?2:1),"请导入合并后的 DeepSeek 1214 单文件");
    for(size_t i=0;i<fds.size();i++) {
        files.push_back(std::make_unique<Mapped>(fds[i],i?1<<20:8<<20));
        parse(int(i),mode);
    }
    bind(mode);
}
Archive::Archive(Bytes prefix,size_t total) {
    files.push_back(std::make_unique<Mapped>(prefix,total));
    parse(0,Open::Inspect);
    bind(Open::Inspect);
}
void Archive::bind(Open mode) {
    const bool firstOnly=mode==Open::FirstLayer;
    const bool attentionProbe=mode==Open::AttentionProbe;
    const bool mapWeights=mode==Open::Runtime || firstOnly || attentionProbe;
    auto get=[&](const std::string &key,int c,int r=1,int p=1,int type=-1) {
        auto it=tensors.find(key);
        check(it!=tensors.end(),"缺少张量 "+key);
        auto &t=it->second.tensor;
        check(t.cols==c && t.rows==r && t.planes==p && (type<0 || t.type==uint32_t(type)),
              "张量形状或格式错误 "+key);
        if(mapWeights && p==1 && key!="per_layer_token_embd.weight" && key!="token_embd.weight") {
            views.push_back(std::make_unique<View>(it->second));
            t.data=views.back()->data;
        }
        return it->second;
    };
    embedding=get("token_embd.weight",D,V,1,Q6_K);
    head=get("output.weight",D,V,1,Q6_K).tensor;
    if(mapWeights) headView=views.back().get();
    norm=get("output_norm.weight",D,1,1,F32).tensor;
    if(!firstOnly && !attentionProbe) table=get("per_layer_token_embd.weight",256,768022850,1,IQ4_NL);
    check(arrays.at("attention.indexer.source_layers")==std::vector<uint64_t>{2,8,14,20,24,28,32,36} &&
          arrays.at("ple.layers")==std::vector<uint64_t>{1,14} &&
          arrays.at("attention.kv_source_layers")==std::vector<uint64_t>{2,8,14,20},"未知 Engram / KV 共享配置");
    uint64_t base=0;
    for(int j=0;j<48;j++) {
        auto length=arrays.at("ple.head_vocab_sizes")[j];
        check(length>0 && length<=20000000 && arrays.at("ple.head_offsets")[j]==base,
              "Engram 表偏移无效");
        base+=length;
    }
    check(base==768022850,"Engram 表长度不完整");
    for(auto value:arrays.at("engram.token_map")) check(value<99092,"Engram 词元映射无效");
    for(auto value:arrays.at("ple.layer_multipliers"))
        check((value&1) && value<=uint64_t(INT64_MAX)/99092,"Engram 乘数越界");
    for(int i=0;i<(firstOnly?1:Blocks);i++) {
        auto startView=views.size();
        std::string prefix="blk."+std::to_string(i)+".";
        auto matrix=[&](std::string k,int c,int r,int type=-1) {
            return get(prefix+k+".weight",c,r,1,type).tensor;
        };
        auto vec=[&](std::string k,int n){return matrix(k,n,1,F32);};
        auto conn=[&](std::string k) {
            return Connection{matrix(k+"_fn",StreamSize,24,F32),vec(k+"_scale",3),vec(k+"_base",24)};
        };
        Block b;
        b.att=conn("hc_attn"); b.ffn=conn("hc_ffn");
        b.attNorm=vec("attn_norm",D);
        b.qA=matrix("attn_q_a",D,1280); b.qNorm=vec("attn_q_a_norm",1280);
        b.qB=matrix("attn_q_b",1280,Heads*Head);
        b.kv=matrix("attn_kv",D,Head); b.kvNorm=vec("attn_kv_a_norm",Head);
        b.sinks=vec("attn_sinks",Heads);
        b.oA=matrix("attn_output_a",Group,8192); b.oB=matrix("attn_output_b",8192,D);
        b.ffnNorm=vec("ffn_norm",D); b.router=matrix("ffn_gate_inp",D,N,F32);
        b.bias=get(prefix+"exp_probs_b.bias",N,1,1,F32).tensor;
        b.gate=matrix("ffn_gate_shexp",D,M); b.up=matrix("ffn_up_shexp",D,M);
        b.down=matrix("ffn_down_shexp",M,D);
        sources.push_back({get(prefix+"ffn_gate_exps.weight",D,M,N),
                           get(prefix+"ffn_up_exps.weight",D,M,N),
                           get(prefix+"ffn_down_exps.weight",M,D,N)});
        b.clamp=clamps[i]; b.sharedClamp=sharedClamps[i];
        if(i==1 || i==14) {
            b.engram=i==1?0:1;
            b.lookup=matrix("engram_kv",6144,5*D);
            b.lookupGate=matrix("engram_gate",D,H,F32);
        }
        b.ratio=i<2?0:i<20?2:1;
        check(arrays.at("attention.compress_ratios")[i]==uint64_t(b.ratio),"不支持的 KV 压缩比");
        b.source=i<2?-1:i<8?2:i<14?8:i<20?14:20;
        if(b.source==i) {
            b.compress=matrix("attn_compressor_kv",D,Head,BF16);
            if(b.ratio==2) b.compressGate=matrix("attn_compressor_gate",D,Head,BF16);
            b.compressNorm=vec("attn_compressor_norm",Head);
            b.indexK=matrix("indexer.attn_k",Head,IndexDim,BF16);
            b.indexKnorm=vec("indexer.k_norm",IndexDim);
        }
        if(i==b.source || (i>20 && i%4==0)) {
            b.indexQ=matrix("indexer.attn_q_b",1280,IndexHeads*IndexDim,BF16);
            b.indexProj=matrix("indexer.proj",D,IndexHeads,BF16);
        }
        for(size_t j=startView;j<views.size();j++) b.views.push_back(views[j].get());
        layers.push_back(std::move(b));
    }
}
}
