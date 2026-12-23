#include "deep.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>

using namespace stella;
using namespace stella::deep;
namespace {
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void compare(const char *label,const Floats &a,const Floats &b,double threshold) {
    check(a.size()==b.size(),"shape mismatch");
    double aa=0,bb=0,ab=0,err=0;
    for(size_t i=0;i<a.size();i++) {
        double u=a[i],v=b[i];
        aa+=u*u;bb+=v*v;ab+=u*v;err+=(u-v)*(u-v);
    }
    double rel=std::sqrt(err/bb);
    printf("%s n=%zu ref_rms=%.8g cosine=%.10f relative_l2=%.8g\n",label,a.size(),
           std::sqrt(bb/b.size()),ab/std::sqrt(aa*bb),rel);
    check(std::isfinite(rel) && rel<threshold,"relative L2 error is too large");
}
void verifyTensor(Math &fast,Math &ref,Tensor t) {
    constexpr int batch=9;
    Floats x(t.cols*batch),a(t.rows*batch),b(t.rows*batch);
    for(int i=0;i<int(x.size());i++) x[i]=i%32?float((i*73+41)%255-127):127.f;
    fast.linear(t,x.data(),a.data(),batch);
    ref.linear(t,x.data(),b.data(),batch);
    printf("type=%u cols=%d rows=%d ",t.type,t.cols,t.rows);
    compare("integer activation",a,b,1e-5);
}
void verifyLayer(Archive &w) {
    std::atomic_bool stop{};
    Runner fast(w,Options{.threads=6},stop),ref(w,Options{.threads=6,.reference=true},stop);
    check(fast.math.fast(),"Arm dot unavailable");
    auto evaluate=[&](Runner &r,const char *label){
        State s;
        auto t=Clock::now();
        r.embed(s,0);
        r.block(0,{&s,1},0);
        printf("%s layer0 BOS elapsed=%.3fms experts=%llu bytes=%llu route=",label,ms(t),
               (unsigned long long)r.stats.calls,(unsigned long long)r.stats.readBytes);
        for(int j=0;j<K;j++) printf("%d:%.6g ",s.route.ids[j],s.route.weights[j]);
        printf("\n");
        check(r.stats.calls==K && r.stats.readBytes==K*w.sources[0].bytes(),"routing read mismatch");
        return s;
    };
    State a=evaluate(fast,"Arm"),b=evaluate(ref,"FP32");
    int common=0;
    for(int i:a.route.ids) common+=std::count(b.route.ids.begin(),b.route.ids.end(),i);
    printf("route_overlap=%d/%d\n",common,K);
    check(common>=5,"expert mismatch");
    compare("hidden",a.h,b.h,.05);
    Floats x(D),y(D);
    Runner::collapse(a,w.norm,x.data());Runner::collapse(b,w.norm,y.data());
    compare("collapsed",x,y,.05);
    Expert e(w.sources[0],a.route.ids[0]);
    for(auto t:{e.gate,e.up,e.down,w.layers[0].qA}) verifyTensor(fast.math,ref.math,t);
    printf("PASS real first layer\n");
    Tokenizer tokenizer(std::move(w.vocab));
    std::string prompt="中国的首都是哪里？";
    std::vector<int> cuts={-5,-1,int(prompt.size()-3),int(prompt.size()),-2,-4};
    auto ids=tokenizer.encode({reinterpret_cast<const byte*>(prompt.data()),prompt.size()},cuts);
    std::string decoded;
    printf("DeepSeek test prompt ids=");
    for(int id:ids) { printf(" %d",id);decoded+=tokenizer.decode(id); }
    puts("");
    check(decoded=="<｜begin▁of▁sentence｜><｜User｜>"+prompt+"<｜Assistant｜></think>" && ids.size()<=16,
          "template roundtrip failed");
    std::vector<State> batch(ids.size());
    for(size_t i=0;i<ids.size();i++) fast.embed(batch[i],ids[i]);
    auto t=Clock::now();
    fast.block(0,batch,0);
    printf("layer0 prompt batch=%zu elapsed=%.3fms\n",ids.size(),ms(t));
    Floats one,many;
    for(size_t j=0;j<ids.size();j++) {
        State s;
        fast.embed(s,ids[j]);
        fast.block(0,{&s,1},int(j));
        one.insert(one.end(),s.h.begin(),s.h.end());
        many.insert(many.end(),batch[j].h.begin(),batch[j].h.end());
    }
    compare("causal batch vs sequential",many,one,1e-5);
    puts("PASS prompt, tokenizer and causal batch");
}
void verifyTail(Archive &a) {
    Math fast(6),ref(6,true);
    // This layer straddles the original third and fourth shards. Check all three matrices.
    Expert e(a.sources.at(32),1);
    for(auto t:{e.gate,e.up,e.down,a.layers.at(39).qA,a.layers.at(20).up}) verifyTensor(fast,ref,t);
    auto table=a.table.tensor;
    std::vector<byte> raw(table.stride);
    Floats row(table.cols);
    table.data=raw.data();
    for(auto id:{0,384006168,768022849}) {
        a.table.readAt(id*table.stride,table.stride,raw.data());
        unpack(table,0,row.data());
        auto energy=dot(row.data(),row.data(),table.cols);
        check(std::isfinite(energy),"non-finite Engram row");
        printf("IQ4_NL table row=%d squared_norm=%.7g\n",id,energy);
    }
    puts("PASS tail matrices, original split boundary and table");
}
void summary(Archive &a) {
    printf("weights=%zu bytes=%llu layers=%zu vocab=%zu merges=%zu\n",a.tensors.size(),
           (unsigned long long)a.fileBytes,a.layers.size(),a.vocab.tokens.size(),a.vocab.merges.size());
    for(auto &[name,values]:a.arrays) {
        printf("%s",name.c_str());
        for(size_t j=0;j<std::min<size_t>(values.size(),48);j++) printf(" %llu",(unsigned long long)values[j]);
        puts("");
    }
    printf("clamps");
    for(int i=0;i<Blocks;i++) printf(" %.2g/%.2g",a.clamps[i],a.sharedClamps[i]);
    puts("");
    for(int i=0;i<int(a.vocab.tokens.size());i++) {
        auto &s=a.vocab.tokens[i];
        if(i<8 || (s.size()<60 && (s.find("User")!=std::string::npos ||
           s.find("Assistant")!=std::string::npos || s.find("think")!=std::string::npos)))
            printf("id=%d %s\n",i,s.c_str());
    }
}
// Compare two schedules using actual model projections on deterministic input
// rows. This probes the attention component, not end-to-end generation.
void verifyAttention(Archive &a) {
    std::atomic_bool stop=false;
    auto schedule=[&](int batch,bool disk) {
        Options o;
        o.context=32768;o.threads=6;
        char name[]="./stella-kv-XXXXXX";
        if(disk) {
            o.kvFd=mkstemp(name);
            check(o.kvFd>=0 && unlink(name)==0,"cannot open temporary KV scratch");
        }
        Runner r(a,o,stop);
        if(disk) close(o.kvFd);
        Floats result;
        Floats x(batch*D),y(batch*D);
        auto fill=[&](int pos,int n) {
            for(int s=0;s<n;s++) for(int i=0;i<D;i++) {
                unsigned t=unsigned(pos+s)*249533u+unsigned(i)*864349u+587u;
                t^=t>>13;t*=0x7feb352dU;t^=t>>16;
                x[s*D+i]=int(t&65535u)/32768.f-1.f;
            }
        };
        auto verify=[&](int s,int visible) {
            const auto &ids=r.selection[s].ids;
            check(int(ids.size())==std::min(TopK,visible),"unexpected top-k count");
            int last=-1;
            for(int k:ids) {
                check(k>last && k<visible,"non-causal or duplicate attention candidate");
                last=k;
            }
        };
        for(int layer:{2,20}) {
            int ratio=a.layers[layer].ratio;
            int length=ratio*TopK+13;
            auto t=Clock::now();
            for(int p=0;p<length;p+=batch) {
                int n=std::min(length-p,batch);
                fill(p,n);
                r.attention(layer,x.data(),y.data(),p,n);
                for(int j=0;j<n;j++) {
                    verify(j,(p+j+1)/ratio);
                    if(p+j>=length-20) result.insert(result.end(),y.begin()+j*D,y.begin()+(j+1)*D);
                }
            }
            printf("attention layer=%d positions=%d batch=%d scratch=%d elapsed=%.2fs\n",layer,length,batch,disk,ms(t)/1000);
            a.layers[layer].release();
        }
        // Exercise the second candidate level without a 16K full-model run.
        // Repeat prior keys and rows and append one new partially filled block.
        size_t base=size_t(3)*(o.context/2)*(Head+IndexDim)*sizeof(float);
        size_t kbase=base+size_t(o.context)*Head*sizeof(float);
        Floats rows(512*Head),keys(512*IndexDim);
        r.kv.get(base,rows.data(),rows.size()*sizeof(float));
        r.kv.get(kbase,keys.data(),keys.size()*sizeof(float));
        for(int j=1;j<32;j++) {
            r.kv.put(base+j*rows.size()*sizeof(float),rows.data(),rows.size()*sizeof(float));
            r.kv.put(kbase+j*keys.size()*sizeof(float),keys.data(),keys.size()*sizeof(float));
        }
        constexpr int p=CandidateBlocks*CandidateSize;
        fill(p,1);
        r.attention(20,x.data(),y.data(),p,1);
        verify(0,p+1);
        auto &cand=r.selection[0].candidates;
        check(cand.size()==size_t(p-CandidateSize+1) && cand.back()==p,"latest partial candidate block missing");
        r.memory[24].window=r.memory[20].window;
        r.attention(24,x.data(),y.data(),p,1);
        verify(0,p+1);
        for(int i:r.selection[0].ids) check(std::binary_search(cand.begin(),cand.end(),i),"selection escaped candidate list");
        result.insert(result.end(),y.begin(),y.begin()+D);
        r.kv.reset();
        return result;
    };
    auto ram=schedule(16,false),disk=schedule(13,true);
    compare("attention RAM vs UFS, odd batch and 2-level candidates",ram,disk,.015);
    puts("PASS real projections, causal selection, boundary >512 and pinned partial block");
}
void run(std::span<const int> fds,int argc,char **argv) {
    check(argc>=5,"run file output_count question [threads] [cache_mib] [batch] [mode]");
    Options opt;
    opt.context=argc>9?std::stoi(argv[9]):4096;
    opt.threads=argc>5?std::stoi(argv[5]):6;
    opt.cacheMiB=argc>6?std::stoi(argv[6]):512;
    opt.batch=argc>7?std::stoi(argv[7]):16;
    std::string mode=argc>8?argv[8]:"cpu";
    opt.reference=mode=="ref";
    opt.packBatches=mode!="unpacked";
    opt.batchKernel=kernelOption(mode);
    opt.prefetchLayers=mode!="sequential";
    auto start=Clock::now();
    TextEngine engine(fds,opt);
    printf("engine=%s init=%.1fms threads=%d cache=%d batch=%d\n",
           engine.backend().c_str(),ms(start),opt.threads,opt.cacheMiB,opt.batch);
    int limit=std::stoi(argv[3]);
    // The CLI uses | for explicit pre-token boundaries. The app supplies Unicode splits.
    std::string parts=argv[4],text;
    std::vector<int> cuts={-5,-1};
    for(size_t begin=0;begin<parts.size();) {
        auto end=parts.find('|',begin);
        text+=parts.substr(begin,end-begin);
        cuts.push_back(int(text.size()));
        if(end==std::string::npos) break;
        begin=end+1;
    }
    cuts.push_back(-2);cuts.push_back(-4);
    auto ids=engine.encode({reinterpret_cast<const byte*>(text.data()),text.size()},cuts);
    printf("ids=");
    for(int i:ids) printf(" %d",i);
    puts("");
    std::string previous;
    if(mode=="reuse") {
        auto partial=ids;
        partial.pop_back();
        engine.generate(partial,1,0,42,[](std::string_view,int,const Usage&){});
    }
    for(int round=0;round<(mode=="reuse" || mode=="cancel"?2:1);round++) {
        engine.cancel=false;
        std::string result;
        auto t=Clock::now();
        auto usage=engine.generate(ids,limit,0,42,[&](std::string_view chunk,int processed,const Usage &u) {
            if(mode=="cancel" && round==0 && u.layer==4) engine.cancel=true;
            if(!chunk.empty()) {
                result+=chunk;
                printf("T%d %.2fs text=%s\n",u.generated,ms(t)/1000,result.c_str());
            } else if(u.layer==1 || (!u.generated && (u.layer==0 || u.layer%5==0))) {
                printf("elapsed=%.2fs prompt=%d/%d layer=%d routed_read=%.2fGB hit=%llu/%llu\n",
                       ms(t)/1000,processed,u.prompt,u.layer,u.readBytes/1e9,
                       (unsigned long long)u.hits,(unsigned long long)u.calls);
            }
        });
        printf("output=%s\nactual=%s\n",result.c_str(),engine.backend().c_str());
        printf("generated=%d eos=%d stopped=%d reused=%d ttft=%.1fms prefill=%.1fms speed=%.4ft/s p95=%.1fms "
               "read=%.3fGB cached=%.1fMiB hit=%llu/%llu total=%.2fs\n",usage.generated,usage.ended,
               usage.cancelled,usage.reused,usage.first,usage.prefill,usage.speed(),usage.p95,
               usage.readBytes/1e9,usage.cacheBytes/1048576.,(unsigned long long)usage.hits,
               (unsigned long long)usage.calls,ms(t)/1000);
        if(!round && mode=="cancel") check(usage.cancelled && result.empty(),"cancellation failed");
        else check(!usage.cancelled && usage.generated>0,"no text generated");
        if(!round && mode=="reuse") check(usage.reused==int(ids.size())-1,"prefix extension failed");
        if(round && mode=="reuse") check(previous==result && usage.reused==0,"rewind mismatch");
        previous=result;
    }
}
}
int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        check(argc>=3,"usage: stella-deep layer part1 part2 | inspect merged.gguf | run merged.gguf limit prompt");
        std::string mode=argv[1];
        bool first=mode=="layer",attention=mode=="attention";
        std::vector<int> fds;
        for(int i=2;i<(attention?6:first?4:3);i++) {
            check(i<argc,"missing file");
            int fd=open(argv[i],O_RDONLY|O_CLOEXEC);
            check(fd>=0,"cannot open "+std::string(argv[i]));
            fds.push_back(fd);
        }
        if(mode=="run") run(fds,argc,argv);
        else if(attention) {
            Archive a(fds,Open::AttentionProbe);
            verifyAttention(a);
        }
        else {
            check(mode=="inspect" || mode=="plan" || first,"unknown operation");
            Archive a(fds,first?Open::FirstLayer:mode=="plan"?Open::IndexPreview:Open::Runtime);
            summary(a);
            if(first) verifyLayer(a);
            else if(mode=="plan") {
                check(a.views.empty(),"unexpected weight mapping");
                Tokenizer t(std::move(a.vocab));
                puts("PASS planned single-file index shapes and tokenizer, no weight reads");
            } else verifyTail(a);
        }
        for(int fd:fds) close(fd);
        struct rusage ru{};
        getrusage(RUSAGE_SELF,&ru);
        printf("peak_rss=%.2fMiB\n",ru.ru_maxrss/1024.);
        return 0;
    } catch(const std::exception &e) { fprintf(stderr,"Error: %s\n",e.what());return 1; }
}
