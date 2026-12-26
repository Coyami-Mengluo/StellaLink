#include "engine.h"
#include "q4_engine.h"
#include "vk_context.h"
#include "cuda_backend.h"
#include "llama_session.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <memory>
#include <share.h>
#include <windows.h>

using namespace stella;
namespace {
struct File {
    int fd=-1;
    explicit File(const wchar_t *path) {
        check(path!=nullptr,"请选择本地 GGUF");
        fd=_wsopen(path,_O_BINARY|_O_RDONLY|_O_NOINHERIT,_SH_DENYWR);
        check(fd>=0,"无法读取模型。请确认文件完整并关闭正在写入它的应用。");
    }
    ~File(){if(fd>=0) _close(fd);}
};
struct Desktop {
    std::unique_ptr<Session> session;
    Engine *regular=nullptr;
    int cut=0;
};
using OutputFn=int(*)(const char*,int,int,int,int,double);
using ExchangeFn=int(*)(int,int,const float*,int,float*,int);
void copyText(char *out,int length,const char *text) {
    if(!out || length<=0) return;
    size_t n=std::min<size_t>(length-1,std::strlen(text));
    std::memcpy(out,text,n);
    out[n]=0;
}
template<class F> int boundary(char *error,int length,F action) noexcept {
    try {action();return 1;}
    catch(const Cancelled&){copyText(error,length,"已停止");}
    catch(const std::bad_alloc&){copyText(error,length,"内存不足，请降低上下文或缓存上限");}
    catch(const std::exception &e){copyText(error,length,e.what());}
    catch(...){copyText(error,length,"Windows 推理出错");}
    return 0;
}
uint64_t budget() {
    MEMORYSTATUSEX m{};
    m.dwLength=sizeof(m);
    check(GlobalMemoryStatusEx(&m),"无法获取 Windows 内存用量");
    return std::min<uint64_t>(m.ullAvailPhys*4/5,m.ullAvailPageFile*4/5);
}
bool qwen4(int fd) {return q4::candidate(Mapped(fd,128ull<<20));}
}
#define API extern "C" __declspec(dllexport)
API int sl_cuda(int64_t *stats,char *name,int length,char *error,int cap) {
    return boundary(error,cap,[&] {
        auto device=cuda::detect();
        stats[0]=int64_t(device.budget);
        stats[1]=device.driver;
        stats[2]=device.major;
        stats[3]=device.minor;
        copyText(name,length,device.name.c_str());
    });
}
API int sl_graphics(int64_t *stats,char *name,int length,char *error,int cap) {
    return boundary(error,cap,[&] {
        vk::Context ctx;
        ctx.open(false,64ull<<30,false,vk::Compute::Dense);
        stats[0]=int64_t(ctx.limit);
        stats[1]=ctx.caps.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        stats[2]=VK_API_VERSION_MAJOR(ctx.caps.apiVersion);
        stats[3]=VK_API_VERSION_MINOR(ctx.caps.apiVersion);
        copyText(name,length,ctx.caps.deviceName);
    });
}
API int sl_inspect(const wchar_t *path,int64_t *v,char *title,int len,char *error,int cap) {
    return boundary(error,cap,[&] {
        File file(path);
        try {
            if(qwen4(file.fd)) {
                q4::Layout w(file.fd,false);
                int64_t fields[]={w.layers,w.dim,w.context,12,10,6,0,w.experts,w.dominant,
                    int64_t(w.file.size),int64_t(w.kvPerToken()),w.vocabSize,0};
                std::copy(std::begin(fields),std::end(fields),v);
                copyText(title,len,w.name.c_str());
            } else {
                Weights w(file.fd,false);
                int64_t fields[]={w.layers,w.dim,w.context,w.archId,int(w.vocab.chat),int(w.vocab.split),
                    w.vocab.addBos,w.experts,w.dominant,int64_t(w.file.size),int64_t(w.kvBytes(1)),w.vocabSize,
                    w.layers>1 && !w.interval && w.kvLayers==w.layers};
                std::copy(std::begin(fields),std::end(fields),v);
                copyText(title,len,w.name.c_str());
            }
        } catch(const std::runtime_error &reason) {
            try {
                auto m=compat::inspect(file.fd);
                int64_t fields[]={m.layers,m.dim,m.context,compat::Architecture,
                    int(m.thinking?Chat::Qwen:Chat::Plain),int(Split::Spm),0,m.experts,m.quant,
                    int64_t(m.size),int64_t(m.kv),m.vocab,0};
                std::copy(std::begin(fields),std::end(fields),v);
                copyText(title,len,m.name.c_str());
            } catch(const std::exception &other) {
                throw std::runtime_error(std::string(reason.what())+" · "+other.what());
            }
        }
    });
}
API Desktop *sl_open_v2(const wchar_t *path,int context,int threads,int cache,int disk,int cut,int suffix,int gpu,int vramMiB,
                     int engine,int chat,int ramMiB,int cudaAllLayers,int64_t *stats,char *error,int cap) {
    std::unique_ptr<Desktop> result;
    int ok=boundary(error,cap,[&] {
        File file(path);
        check(threads>0 && threads<=256 && cache>=-1 && cache<=65536 && context>=64 && context<=16777216 &&
              vramMiB>=0 && vramMiB<=1048576 && gpu>=0 && gpu<=3 && (engine==0 || engine==1) &&
              disk>=0 && disk<=2 && ramMiB>=0 && ramMiB<=4194304,
              "运行参数无效");
        auto model=std::make_unique<Desktop>();
        Options opt;
        opt.context=context;opt.threads=threads;opt.cacheMiB=std::max(cache,0);opt.kvFd=disk==1?0:-1;
        opt.autoExperts=cache<0;
        opt.cudaAllLayers=cudaAllLayers!=0;
        opt.autoStorage=disk==2;
        opt.memoryLimit=budget();opt.batch=16;opt.streamWeights=true;
        if(ramMiB) opt.memoryLimit=std::min<uint64_t>(opt.memoryLimit,uint64_t(ramMiB)<<20);
        check(opt.memoryLimit>=(320ull<<20),"内存预算至少需要 320 MiB，请提高预算或关闭其他应用");
        opt.cut=cut;opt.suffix=suffix!=0;
        if(engine==1) {
            opt.gpuLimit=uint64_t(vramMiB)<<20;
            model->session=compat::open(file.fd,opt,chat,gpu);
            stats[0]=int64_t(_filelengthi64(file.fd));
            stats[1]=0;
            result=std::move(model);
            return;
        }
        if(gpu) {
            opt.gpu=Offload::Dense;
            opt.gpuContext=context;
            opt.gpuLimit=vramMiB?uint64_t(vramMiB)<<20:64ull<<30;
            if(gpu!=3) {
                try {
                    opt.gpuLimit=std::min(opt.gpuLimit,cuda::detect().budget);
                    opt.cuda=true;
                } catch(const std::exception &) {
                    // Explicit CUDA requests should show the driver error.
                    opt.cuda=gpu==2;
                }
            }
            // Plan the split before reading the layers for validation. The
            // real graph rechecks this budget before its first allocation.
            if(!opt.cuda) try {
                vk::Context probe;
                probe.open(false,opt.gpuLimit,false,vk::Compute::Dense);
                opt.gpuLimit=probe.limit;
            } catch(const std::exception &) {
                // The engine reports the loader/driver error with the fallback.
            }
        }
        if(qwen4(file.fd)) {
            if(opt.autoExperts) opt.cacheMiB=std::min<int>(512,int(opt.memoryLimit>>23));
            check(!cut && !suffix,"Qwen4 暂只支持 Windows 本地推理");
            opt.gpu=Offload::None;
            opt.gpuContext=0;
            auto session=std::make_unique<q4::TextEngine>(file.fd,opt);
            stats[0]=int64_t(_filelengthi64(file.fd));
            stats[1]=int64_t(session->storageStats().capacity);
            model->session=std::move(session);
        } else {
            auto session=std::make_unique<Engine>(file.fd,opt);
            stats[0]=int64_t(session->weightBytes());
            stats[1]=int64_t(session->sessionKvBytes());
            model->regular=session.get();
            model->session=std::move(session);
        }
        model->cut=cut;
        result=std::move(model);
    });
    return ok?result.release():nullptr;
}
API int sl_generate_v2(Desktop *model,const unsigned char *text,int length,const int *cuts,int count,
                    int limit,float temp,uint32_t seed,float topP,OutputFn sink,ExchangeFn exchange,
                    double *metrics,int metricCount,char *error,int cap) {
    return boundary(error,cap,[&]{
        check(metrics && metricCount==21,"指标参数无效");
        check(model && sink && length>=0 && length<=(16<<20) && count>0 && count<=(4<<20),
              "输入过长或模型未加载");
        auto &session=*model->session;
        auto input=session.encode({text,size_t(length)},{cuts,size_t(count)});
        auto emit=[&](std::string_view bytes,int at,const Usage &u) {
            if(!sink(bytes.data(),int(bytes.size()),at,u.prompt,u.generated,u.speed()))
                session.cancel.store(true);
        };
        Usage u;
        if(model->cut) {
            check(exchange && model->regular,"协同连接未就绪");
            u=model->regular->generateSplit(input,limit,temp,seed,emit,topP,
                [&](int pos,int n,std::span<const float> values,std::span<float> output){
                    if(!exchange(pos,n,values.data(),int(values.size()),output.data(),int(output.size()))) {
                        if(session.cancel.load()) throw Cancelled{};
                        throw std::runtime_error("协同连接中断，本次生成已停止");
                    }
                });
        } else {
            check(!exchange,"本机引擎不能使用分层连接");
            u=session.generate(input,limit,temp,seed,emit,topP);
        }
        double values[]={double(u.prompt),double(u.reused),double(u.generated),u.prefill,u.first,u.speed(),
                         double(u.cancelled),double(u.ended),double(u.kvStorageBytes),double(u.gpuCalls),
                         double(u.hits),double(u.calls),double(u.readBytes),double(u.cacheBytes),
                         double(u.gpuExpertHits),double(u.gpuExpertCalls),double(u.expertUploadBytes),
                         u.expertReadMs,u.expertCopyMs,u.routeWaitMs,double(u.layerUploadBytes)};
        std::copy(std::begin(values),std::end(values),metrics);
    });
}
API int sl_suffix(Desktop *model,int pos,int n,const float *values,int size,float *reply,int returned,
                  char *error,int cap) {
    return boundary(error,cap,[&] {
        check(model && model->regular && values && size>0 && returned>=0 && (!returned || reply),
              "分层输入无效");
        model->regular->suffixStep(pos,n,{values,size_t(size)},{reply,size_t(returned)});
    });
}
API int sl_memory(Desktop *model,int64_t *values,int count,char *error,int cap) {
    return boundary(error,cap,[&] {
        check(model && values && count==18,"内存状态参数无效");
        if(!model->regular) {std::fill_n(values,count,0);return;}
        auto p=model->regular->memoryPlan();
        uint64_t data[]={p.ramLimit,p.reserved,p.gpuBytes,p.gpuWeights,p.ramWeights,p.fileWeights,
                         p.gpuKv,p.ramKv,p.diskKv,p.diskAllocated,uint64_t(p.gpuLayers),uint64_t(p.cpuLayers),
                         p.expertLimit,p.expertBytes,p.directRead,p.gpuExpertCapacity,p.gpuExpertBytes,p.activeGpuKv};
        std::memcpy(values,data,sizeof(data));
    });
}
API int sl_backend(Desktop *model,char *out,int length,char *error,int cap) {
    return boundary(error,cap,[&]{copyText(out,length,model->session->backend().c_str());});
}
API int sl_reset(Desktop *model,char *error,int cap) {
    return boundary(error,cap,[&]{model->session->clear();});
}
API void sl_cancel(Desktop *model,int cancel) {if(model) model->session->cancel.store(cancel!=0);}
API void sl_close(Desktop *model) {delete model;}
