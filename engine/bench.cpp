#include "engine.h"
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#include <stdexcept>

using namespace stella;
using Clock=std::chrono::steady_clock;

static std::vector<int> prompt(Engine &e,std::string_view text,int repeat=0) {
    std::vector<byte> utf8;
    std::vector<int> cuts;
    auto add=[&](std::string_view v) {
        utf8.insert(utf8.end(),v.begin(),v.end());
        cuts.push_back(int(utf8.size()));
    };
    cuts.push_back(-1);add("user");add("\n");
    if(repeat) {
        for(int i=0;i<repeat;i++) {add("星空");add(i+1==repeat?"。\n":"。");}
        add("中国的首都是哪里");add("？");
    } else add(text);
    cuts.push_back(-2);add("\n");cuts.push_back(-1);add("assistant");add("\n");
    cuts.push_back(-3);add("\n\n");cuts.push_back(-4);add("\n\n");
    return e.encode(utf8,cuts);
}
int main(int argc,char **argv) {
    if(argc<2) {
        fprintf(stderr,"Usage: stella-bench FILE [limit threads cacheMiB batch rounds question mode context gpuContext]\n");
        return 2;
    }
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        auto arg=[&](int i,int def){return i<argc?std::stoi(argv[i]):def;};
        Options opt;
        int limit=arg(2,48),rounds=arg(6,1);
        opt.threads=arg(3,4);opt.cacheMiB=arg(4,0);opt.batch=arg(5,8);opt.context=arg(9,1024);
        opt.gpuContext=arg(10,0);
        std::string mode=argc>8?argv[8]:"cpu";
        opt.reference=mode=="ref";
        opt.packBatches=mode!="unpacked";
        opt.batchKernel=kernelOption(mode);
        opt.gpu=mode=="gpu"?Offload::Vulkan:mode=="graph"?Offload::Graph:
                mode.starts_with("dense")?Offload::Dense:Offload::None;
        int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
        check(fd>=0,"open failed");
        auto t=Clock::now();
        Engine e(fd,opt); close(fd);
        if(opt.gpu==Offload::Dense) check(e.backend().starts_with("Vulkan"),e.backend());
        printf("backend=%s load_ms=%.0f threads=%d ctx=%d batch=%d cache=%d MiB packed=%d\n",
            e.backend().c_str(),std::chrono::duration<double,std::milli>(Clock::now()-t).count(),
            opt.threads,opt.context,opt.batch,opt.cacheMiB,opt.packBatches);
        for(int i=0;i<rounds;i++) {
            std::string_view message=argc>7?argv[7]:"请用中文介绍一下月球。";
            int repeats=mode=="denselong" || mode=="cpulong"?arg(7,1024):0;
            check(repeats>=0 && repeats<=opt.context,"invalid repeat count");
            auto ids=prompt(e,message,repeats);
            printf("ids:");for(size_t j=0;j<std::min<size_t>(ids.size(),64);j++) printf(" %d",ids[j]);
            if(ids.size()>64) printf(" ...");
            printf("\n");
            Usage u=e.generate(ids,limit,0,42,[&](auto str,int,const Usage &info){
                if(!str.empty()) fwrite(str.data(),1,str.size(),stdout);
                if(mode.ends_with("cancel") && info.generated==3) e.cancel=true;
            });
            struct rusage mem{};getrusage(RUSAGE_SELF,&mem);
            printf("\nround=%d prompt=%d reuse=%d prefill_ms=%.1f ttft_ms=%.1f n=%d decode_ms=%.1f t/s=%.3f p95_ms=%.1f"
                   " hit=%llu calls=%llu req_MiB=%.2f cache_MiB=%.2f peak_RSS_MiB=%.1f stop=%d eos=%d gpu=%llu\n",
                   i+1,u.prompt,u.reused,u.prefill,u.first,u.generated,u.decode,u.speed(),u.p95,
                   (unsigned long long)u.hits,(unsigned long long)u.calls,u.readBytes/1048576.,
                   u.cacheBytes/1048576.,mem.ru_maxrss/1024.,u.cancelled,u.ended,(unsigned long long)u.gpuCalls);
            printf("actual=%s\n",e.backend().c_str());
            if(opt.gpu==Offload::Dense && !opt.gpuContext)
                check(e.backend().starts_with("Vulkan"),e.backend());
            e.cancel=false;
            if(!mode.ends_with("reuse")) e.clear();
        }
    } catch(const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
