// Small, opt-in Android device probe. Reads a local GGUF, never copies it.
// Usage: stella-llama-probe model.gguf [vulkan|cpu] [context] [threads]
#include "llama_session.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>

using namespace stella;

int main(int argc,char **argv) try {
    check(argc>=2 && argc<=5,"usage: stella-llama-probe model.gguf [vulkan|cpu] [context] [threads]");
    bool gpu=argc>2 && std::string_view(argv[2])=="vulkan";
    Options opt;
    opt.context=argc>3?std::atoi(argv[3]):1024;
    opt.threads=argc>4?std::atoi(argv[4]):4;
    opt.memoryLimit=uint64_t{4}<<30;
    int fd=open(argv[1],O_RDONLY|O_CLOEXEC);
    check(fd>=0,"open failed");
    using Clock=std::chrono::steady_clock;
    auto started=Clock::now();
    const auto meta=compat::inspect(fd);
    std::printf("preflight arch=%s layers=%d dim=%d vocab=%d\n",meta.arch.c_str(),meta.layers,meta.dim,meta.vocab);
    std::fflush(stdout);
    auto session=compat::open(fd,opt,int(Chat::Qwen),gpu?3:0);
    close(fd);
    std::printf("%s load=%.2fs\n",session->backend().c_str(),std::chrono::duration<double>(Clock::now()-started).count());
    std::fflush(stdout);
    auto test=[&](const char *query,int limit) {
        const auto question=std::string("user\n")+query;
        const auto prompt=question+"\n"+"assistant\n"+"\n\n"+"\n\n";
        const int q=int(question.size());
        const int cuts[]={-1,q,-2,q+1,-1,q+11,-3,q+13,-4,q+15};
        const auto tokens=session->encode(Bytes(reinterpret_cast<const byte*>(prompt.data()),prompt.size()),cuts);
        std::string answer;
        const auto usage=session->generate(tokens,limit,0,42,[&](auto piece,int,const Usage &){
            answer+=piece;
        });
        std::printf("prompt=%d reused=%d generated=%d first=%.1fms speed=%.2f GPU batches=%llu text=%s\n",
            usage.prompt,usage.reused,usage.generated,usage.first,usage.speed(),
            static_cast<unsigned long long>(usage.gpuCalls),answer.c_str());
        std::fflush(stdout);
        check(usage.generated>0,"no output");
        return answer;
    };
    const char *query="请用一句中文回答：中国的首都是哪里？";
    auto answer=test(query,24);
    check(answer.find("北京")!=std::string::npos,"unexpected answer");
    check(test(query,24)==answer,"warm prefix mismatch");
    session->clear();
    const char *numbers="请按照顺序写出一到五十的中文数字，每个数字之间用一个顿号隔开。只列数字，不要任何说明。";
    auto sequence=test(numbers,48);
    check(sequence.find("一、二、三")!=sequence.npos || sequence.find("1,2,3")!=sequence.npos ||
          sequence.find("1、2、3")!=sequence.npos,"unexpected sequence");
    session->clear();
    check(sequence==test(numbers,48),"different answers after reset");
    check(!gpu || session->backend().starts_with("Vulkan"),"Vulkan fallback");
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
