#pragma once
#include "gguf.h"
#include "token.h"
#include "math.h"
#include "project.h"
#include <functional>
#include <atomic>
#include <string_view>

namespace stella {
struct Options {
    int context=2048;
    int threads=4;
    int cacheMiB=0;
    bool reference=false;
    bool packBatches=true;
    int batch=8;
    Offload gpu=Offload::None;
    uint64_t memoryLimit=0;
    int kvFd=-1;
    bool streamWeights=false;
    bool prefetchLayers=true;
    BatchKernel batchKernel=BatchKernel::Auto;
    int gpuContext=0;
    bool portable=false;
};
struct Usage {
    int prompt=0, reused=0, generated=0;
    double prefill=0, first=0, decode=0;
    uint64_t hits=0, calls=0, readBytes=0, cacheBytes=0;
    uint64_t gpuCalls=0;
    uint64_t kvStorageBytes=0;
    int layer=0;
    double p95=0;
    bool cancelled=false, ended=false;
    double speed() const {return generated>1 && decode>0?(generated-1)*1000/decode:0;}
};
using Stream = std::function<void(std::string_view,int,const Usage&)>;
struct Cancelled {};
class Session {
public:
    std::atomic_bool cancel{false};
    virtual ~Session()=default;
    virtual std::vector<int> encode(Bytes text,std::span<const int> cuts) const=0;
    virtual Usage generate(const std::vector<int> &prompt,int limit,float temperature,
                           uint32_t seed,const Stream &output,float topP=0.9f)=0;
    virtual void clear()=0;
    virtual std::string backend() const=0;
};
using Step=std::function<void(std::span<const int>,bool,Usage&)>;
void softmax(float *values,int count);
Usage generateText(const Options &opt,const Tokenizer &tokenizer,std::vector<int> &prefix,
                   Floats &logits,std::atomic_bool &cancel,const std::vector<int> &prompt,
                   int limit,float temp,uint32_t seed,const Stream &emit,const Step &forward,
                   Usage &usage,float topP);
class Engine final: public Session {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Engine(int fd,const Options &options);
    ~Engine() override;
    const Weights &weights() const;
    std::vector<int> encode(Bytes text,std::span<const int> cuts) const override;
    Usage generate(const std::vector<int> &prompt,int limit,float temperature,
                   uint32_t seed,const Stream &output,float topP=0.9f) override;
    void clear() override;
    std::string backend() const override;
};
}
