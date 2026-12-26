#pragma once
#include "cuda_backend.h"
#include <windows.h>
#include <algorithm>
#include <stdexcept>
#include <utility>

// Use only the public 64-bit NVIDIA Driver API. Dynamic loading keeps
// the same executable usable on AMD, Intel and CPU-only PCs.
namespace stella::cuda {
using Ptr=uint64_t;
using Handle=void*;
static_assert(sizeof(void*)==8 && sizeof(int)==4);

struct Driver {
    HMODULE lib=nullptr;
    template<class T> T entry(const char *key) {
        auto p=GetProcAddress(lib,key);
        if(!p) throw std::runtime_error(std::string("CUDA 驱动缺少 ")+key);
        return reinterpret_cast<T>(p);
    }
#define FN(name,...) int (WINAPI *name)(__VA_ARGS__)=nullptr
    FN(cuInit,unsigned);
    FN(cuDriverGetVersion,int*);
    FN(cuGetErrorName,int,const char**);
    FN(cuDeviceGetCount,int*);
    FN(cuDeviceGet,int*,int);
    FN(cuDeviceGetName,char*,int,int);
    FN(cuDeviceGetAttribute,int*,int,int);
    FN(cuDevicePrimaryCtxRetain,Handle*,int);
    FN(cuDevicePrimaryCtxRelease_v2,int);
    FN(cuCtxPushCurrent_v2,Handle);
    FN(cuCtxPopCurrent_v2,Handle*);
    FN(cuMemGetInfo_v2,size_t*,size_t*);
    FN(cuMemAlloc_v2,Ptr*,size_t);
    FN(cuMemFree_v2,Ptr);
    FN(cuMemcpyHtoD_v2,Ptr,const void*,size_t);
    FN(cuMemAllocHost_v2,void**,size_t);
    FN(cuMemFreeHost,void*);
    FN(cuMemcpyHtoDAsync_v2,Ptr,const void*,size_t,Handle);
    FN(cuEventCreate,Handle*,unsigned);
    FN(cuEventRecord,Handle,Handle);
    FN(cuEventSynchronize,Handle);
    FN(cuEventDestroy_v2,Handle);
    FN(cuMemcpyDtoH_v2,void*,Ptr,size_t);
    FN(cuModuleLoadDataEx,Handle*,const void*,unsigned,int*,void**);
    FN(cuModuleUnload,Handle);
    FN(cuModuleGetFunction,Handle*,Handle,const char*);
    FN(cuModuleGetGlobal_v2,Ptr*,size_t*,Handle,const char*);
    FN(cuLaunchKernel,Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void**,void**);
    FN(cuStreamSynchronize,Handle);
    FN(cuStreamCreate,Handle*,unsigned);
    FN(cuStreamDestroy_v2,Handle);
    FN(cuStreamBeginCapture_v2,Handle,int);
    FN(cuStreamEndCapture,Handle,Handle*);
    FN(cuGraphInstantiateWithFlags,Handle*,Handle,uint64_t);
    FN(cuGraphLaunch,Handle,Handle);
    FN(cuGraphExecDestroy,Handle);
    FN(cuGraphDestroy,Handle);
#undef FN

    void ok(int status,const char *where) const {
        if(status==0) return;
        const char *reason=nullptr;
        cuGetErrorName(status,&reason);
        throw std::runtime_error(std::string("CUDA ")+where+" · "+(reason?std::string(reason):std::to_string(status)));
    }
    Driver() {
        lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        check(lib,"未检测到 NVIDIA CUDA 驱动");
        try {
#define LOAD(name) name=entry<decltype(name)>(#name)
            LOAD(cuGetErrorName);LOAD(cuInit);LOAD(cuDriverGetVersion);
            LOAD(cuDeviceGetCount);LOAD(cuDeviceGet);LOAD(cuDeviceGetName);LOAD(cuDeviceGetAttribute);
            LOAD(cuDevicePrimaryCtxRetain);LOAD(cuDevicePrimaryCtxRelease_v2);
            LOAD(cuCtxPushCurrent_v2);LOAD(cuCtxPopCurrent_v2);
            LOAD(cuMemGetInfo_v2);LOAD(cuMemAlloc_v2);LOAD(cuMemFree_v2);
            LOAD(cuMemcpyHtoD_v2);LOAD(cuMemcpyDtoH_v2);
            LOAD(cuModuleLoadDataEx);LOAD(cuModuleUnload);LOAD(cuModuleGetFunction);
            LOAD(cuModuleGetGlobal_v2);
            LOAD(cuLaunchKernel);LOAD(cuStreamSynchronize);
            try {
                LOAD(cuMemAllocHost_v2);LOAD(cuMemFreeHost);
                LOAD(cuEventCreate);LOAD(cuEventRecord);LOAD(cuEventSynchronize);LOAD(cuEventDestroy_v2);
                LOAD(cuMemcpyHtoDAsync_v2);
            } catch(const std::exception &) {cuMemcpyHtoDAsync_v2=nullptr;}
            try {
                LOAD(cuStreamCreate);LOAD(cuStreamDestroy_v2);
                LOAD(cuStreamBeginCapture_v2);LOAD(cuStreamEndCapture);
                LOAD(cuGraphDestroy);LOAD(cuGraphExecDestroy);LOAD(cuGraphLaunch);
                LOAD(cuGraphInstantiateWithFlags);
            } catch(const std::exception &) { cuGraphInstantiateWithFlags=nullptr; }
#undef LOAD
            ok(cuInit(0),"初始化");
        } catch(...) {FreeLibrary(lib);throw;}
    }
    static Driver &get() {
        // Keep the DLL loaded for process lifetime. Avoid driver calls
        // from a DLL detach handler under the loader lock.
        static Driver instance;
        return instance;
    }
};
struct Primary {
    Driver &api=Driver::get();
    int id;
    Handle ctx=nullptr;
    explicit Primary(int device):id(device) {
        api.ok(api.cuDevicePrimaryCtxRetain(&ctx,id),"创建设备上下文");
    }
    Primary(const Primary&)=delete;
    ~Primary() {api.cuDevicePrimaryCtxRelease_v2(id);}
};
struct Current {
    Driver &api;
    explicit Current(Primary &p):api(p.api) {api.ok(api.cuCtxPushCurrent_v2(p.ctx),"切换设备上下文");}
    Current(const Current&)=delete;
    ~Current() {Handle prev=nullptr;api.cuCtxPopCurrent_v2(&prev);}
};
class Gpu {
    Primary primary;
    Driver &api;
    Handle module=nullptr;
    Handle capture=nullptr,stream=nullptr;
    Handle graphs[3]={};
    bool replay=true;
    std::vector<Ptr> allocated;
    std::unordered_map<const byte*,Ptr> resident;
    // HostWeights can replace the source bytes after verification. The
    // Tensor objects themselves remain in the same model for this session.
    std::unordered_map<const Tensor*,Ptr> staged;
    struct Tile {void *host=nullptr;Handle done=nullptr;bool busy=false;};
    Tile tiles[3];
    unsigned nextTile=0;
    size_t pinned=0;
public:
    Device device;
    uint64_t used=0,limit=0;
    explicit Gpu(Device info,uint64_t maxBytes);
    Gpu(const Gpu&)=delete;
    ~Gpu();
    Current use() {return Current(primary);}
    Handle kernel(const char *name) {
        Handle fun=nullptr;
        api.ok(api.cuModuleGetFunction(&fun,module,name),name);
        return fun;
    }
    Ptr reserve(size_t size) {
        check(size && size<=limit-used,"CUDA 显存预算不足");
        allocated.emplace_back(0);
        api.ok(api.cuMemAlloc_v2(&allocated.back(),size),"分配显存");
        used+=size;
        return allocated.back();
    }
    void upload(Ptr dst,const void *p,size_t len) {api.ok(api.cuMemcpyHtoD_v2(dst,p,len),"写入显存");}
    void initUploads(size_t size);
    void uploadPlane(Ptr dest,const void *data,size_t size);
    void copy(void *dst,Ptr p,size_t len) {api.ok(api.cuMemcpyDtoH_v2(dst,p,len),"读取显存");}
    void sync() {api.ok(api.cuStreamSynchronize(nullptr),"等待计算");}
    // Only shape-stable batches are captured. Tokens, rotary phases and
    // the absolute KV position live in a refreshed device input block.
    template<class Submit> void commands(int slot,Submit submit) {
        if(slot<0 || !replay || !api.cuGraphInstantiateWithFlags) {submit();return;}
        auto &exec=graphs[slot];
        if(!exec) {
            if((!capture && api.cuStreamCreate(&capture,1)) || api.cuStreamBeginCapture_v2(capture,2)) {
                replay=false;submit();return;
            }
            stream=capture;
            Handle graph=nullptr;
            try {submit();}
            catch(...) {
                stream=nullptr;
                api.cuStreamEndCapture(capture,&graph);
                if(graph) api.cuGraphDestroy(graph);
                throw;
            }
            stream=nullptr;
            int status=api.cuStreamEndCapture(capture,&graph);
            if(!status && graph) status=api.cuGraphInstantiateWithFlags(&exec,graph,0);
            if(graph) api.cuGraphDestroy(graph);
            if(status || !exec) {replay=false;submit();return;}
        }
        api.ok(api.cuGraphLaunch(exec,nullptr),"执行 CUDA Graph");
    }
    bool graphReady() const {return replay && (graphs[0] || graphs[1] || graphs[2]);}
    Ptr load(const Tensor &t);
    void place(Ptr dst,const Tensor &t);
    void initTables();
    void stage(const Tensor &t,Ptr slot) {staged.emplace(&t,slot);}
    Ptr address(const Tensor &t) const {
        if(!t.data) return 0;
        if(auto it=resident.find(t.data);it!=resident.end()) return it->second;
        return staged.at(&t);
    }
    template<typename... Args> void run(Handle fn,int grid,int batches,Args... args) {
        static_assert(((sizeof(Args)==4 || sizeof(Args)==8) && ...));
        void *params[]={static_cast<void*>(&args)...};
        api.ok(api.cuLaunchKernel(fn,grid,batches,1,128,1,1,0,stream,params,nullptr),"启动计算核");
    }
};
} // namespace stella::cuda
