#include "cuda_driver.h"
#include "cuda_experts.h"
#include "engine.h"
#include "kv_store.h"
#include "dense_tables.h"
#include <cmath>
#include <cstring>

namespace stella::cuda {
namespace {
constexpr const char ptx[]=
#include "cuda_kernels.ptx.h"
;
constexpr int threads(int size) {return (size+127)/128;}
constexpr int warps(int size) {return (size+3)/4;}
bool packedQ8(const Tensor &t) {return t.type==Q8_0 && t.cols%128==0;}
bool supported(uint32_t type) {
    switch(type) {
    case F32:case F16:case BF16:case Q4_0:case Q4_1:case Q5_0:case Q5_1:
    case Q8_0:case Q8_1:case Q2_K:case Q3_K:case Q4_K:case Q5_K:case Q6_K:case Q8_K:
    case IQ1_M:case IQ1_S:case IQ2_S:case IQ2_XS:case IQ2_XXS:case IQ3_S:case IQ3_XXS:
    case IQ4_XS:case IQ4_NL:case MXFP4:case NVFP4:case F8_E4M3:case Q1_0:case Q2_0:
    case TQ1_0:case PTQ1_0:case TQ2_0:case I8:case I16:case I32:case I64:case F64:return true;
    default:return false;
    }
}
// On WDDM cuMemGetInfo can report space that Windows would have to
// page out of dedicated VRAM. Match the physical GPU by PCI address,
// including when another adapter is responsible for the desktop.
uint64_t physicalFree(Driver &api,int device) {
    auto pci=reinterpret_cast<int(WINAPI*)(char*,int,int)>(GetProcAddress(api.lib,"cuDeviceGetPCIBusId"));
    char bus[32]={};
    if(!pci || pci(bus,sizeof(bus),device)) return 0;
    HMODULE lib=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!lib) return 0;
    struct Memory {uint64_t total,free,used;} memory{};
    auto init=reinterpret_cast<int(WINAPI*)()>(GetProcAddress(lib,"nvmlInit_v2"));
    auto done=reinterpret_cast<int(WINAPI*)()>(GetProcAddress(lib,"nvmlShutdown"));
    auto lookup=reinterpret_cast<int(WINAPI*)(const char*,void**)>(GetProcAddress(lib,"nvmlDeviceGetHandleByPciBusId_v2"));
    auto query=reinterpret_cast<int(WINAPI*)(void*,Memory*)>(GetProcAddress(lib,"nvmlDeviceGetMemoryInfo"));
    if(init && done && lookup && query && !init()) {
        void *handle=nullptr;
        if(lookup(bus,&handle) || query(handle,&memory) || memory.free>memory.total) memory={};
        done();
    }
    FreeLibrary(lib);
    return memory.total?std::max<uint64_t>(memory.free,1):0;
}
uint64_t available(Driver &api,int device) {
    size_t free=0,total=0;
    api.ok(api.cuMemGetInfo_v2(&free,&total),"查询显存");
    auto physical=physicalFree(api,device);
    auto usable=std::min(free,total);
    if(physical) usable=std::min(usable,physical);
    return usable*4/5;
}
} // namespace

Device detect() {
    auto &api=Driver::get();
    int count=0;
    api.ok(api.cuDeviceGetCount(&count),"枚举显卡");
    Device best;
    for(int i=0;i<count;i++) {
        Device d;
        api.ok(api.cuDeviceGet(&d.id,i),"识别显卡");
        api.ok(api.cuDeviceGetAttribute(&d.major,75,d.id),"识别计算能力");
        api.ok(api.cuDeviceGetAttribute(&d.minor,76,d.id),"识别计算能力");
        if(10*d.major+d.minor<75) continue;
        try {
            Primary p(d.id);
            Current use(p);
            d.budget=available(api,d.id);
            if(d.budget<=best.budget) continue;
            char name[256]={};
            api.ok(api.cuDeviceGetName(name,sizeof(name),d.id),"读取设备名称");
            d.name=name;
            api.ok(api.cuDriverGetVersion(&d.driver),"读取驱动版本");
            best=std::move(d);
        } catch(const std::exception &) {if(count==1) throw;}
    }
    check(best.id>=0,"没有可用的 CUDA 计算能力 7.5 及以上设备");
    return best;
}

Gpu::Gpu(Device info,uint64_t maxBytes):primary(info.id),api(primary.api),device(std::move(info)) {
    auto current=use();
    limit=std::min({maxBytes,device.budget,available(api,device.id)});
    char log[2048]={};
    int options[]={5,6}; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
    void *values[]={log,reinterpret_cast<void*>(sizeof(log)-1)};
    int e=api.cuModuleLoadDataEx(&module,ptx,2,options,values);
    if(e && *log) throw std::runtime_error(std::string("CUDA PTX 编译失败 ")+log);
    api.ok(e,"编译 PTX");
}
Gpu::~Gpu() {
    try {
        auto current=use();
        api.cuStreamSynchronize(nullptr);
        for(auto &tile:tiles) {
            if(tile.done) api.cuEventDestroy_v2(tile.done);
            if(tile.host) api.cuMemFreeHost(tile.host);
        }
        for(auto graph:graphs) if(graph) api.cuGraphExecDestroy(graph);
        if(capture) api.cuStreamDestroy_v2(capture);
        for(auto ptr:allocated) if(ptr) api.cuMemFree_v2(ptr);
        if(module) api.cuModuleUnload(module);
    } catch(...) {} // Driver shutdown or device loss.
}
// The inference thread can collect the next ready expert while the copy
// engine is transferring this tile. Keep the allocations bounded and
// optional. Older drivers and hosts under pressure use synchronous copies.
void Gpu::initUploads(size_t size) {
    if(!api.cuMemcpyHtoDAsync_v2 || size>(32ull<<20)) return;
    for(auto &tile:tiles) {
        if(api.cuEventCreate(&tile.done,2) || api.cuMemAllocHost_v2(&tile.host,size)) {
            for(auto &t:tiles) {
                if(t.done) api.cuEventDestroy_v2(t.done);
                if(t.host) api.cuMemFreeHost(t.host);
                t={};
            }
            return;
        }
    }
    pinned=size;
}
void Gpu::uploadPlane(Ptr dest,const void *data,size_t size) {
    if(!pinned || size>pinned) return upload(dest,data,size);
    auto &tile=tiles[nextTile++%std::size(tiles)];
    if(tile.busy) api.ok(api.cuEventSynchronize(tile.done),"等待专家传输");
    std::memcpy(tile.host,data,size);
    api.ok(api.cuMemcpyHtoDAsync_v2(dest,tile.host,size,stream),"上传专家权重");
    api.ok(api.cuEventRecord(tile.done,stream),"标记专家传输");
    tile.busy=true;
}
void Gpu::initTables() {
    Ptr dest=0;
    size_t size=0;
    api.ok(api.cuModuleGetGlobal_v2(&dest,&size,module,"stella_iq"),"查找量化表");
    std::vector<uint32_t> lut(STELLA_TABLES_END);
    denseTables(lut.data());
    check(size==lut.size()*4 && size<=limit,"量化表大小不匹配或显存不足");
    upload(dest,lut.data(),size);
    used+=size;
}
Ptr Gpu::load(const Tensor &t) {
    if(!t.data) return 0;
    if(auto it=resident.find(t.data);it!=resident.end()) return it->second;
    check(supported(t.type),std::string("CUDA 尚未适配 ")+typeName(t.type));
    auto dst=reserve(t.bytes());
    place(dst,t);
    resident.emplace(t.data,dst);
    return dst;
}
void Gpu::place(Ptr dst,const Tensor &t) {
    // Bound the staging footprint for multi-GiB matrices and expert banks.
    constexpr size_t chunk=32ull<<20;
    if(packedQ8(t)) {
        // Reorder only the temporary upload tile, never change the GGUF.
        size_t rows=size_t(t.rows)*t.planes;
        size_t tile=std::max<size_t>(1,std::min(rows,(4ull<<20)/t.stride));
        std::vector<byte> temp(tile*t.stride);
        for(size_t start=0;start<rows;start+=tile) {
            size_t n=std::min(tile,rows-start);
            for(size_t r=0;r<n;r++) {
                auto in=t.data+(start+r)*t.stride;
                auto p=temp.data()+r*t.stride;
                for(int j=0;j<t.cols/32;j++) {
                    std::memcpy(p+32*j,in+34*j+2,32);
                    std::memcpy(p+t.cols+2*j,in+34*j,2);
                }
            }
            upload(dst+start*t.stride,temp.data(),n*t.stride);
        }
    } else for(size_t offset=0;offset<t.bytes();offset+=chunk)
        upload(dst+offset,t.data+offset,std::min(chunk,t.bytes()-offset));
}

namespace {
struct Ops {
    Gpu gpu;
    Handle mat1=nullptr,mat4=nullptr,q81=nullptr,q84=nullptr,q88=nullptr,mma=nullptr,glu=nullptr;
    Handle q4k1=nullptr,q4k4=nullptr,q6k1=nullptr,q6k4=nullptr;
    bool usedMma=false,rawLayer=false;
    explicit Ops(uint64_t limit):gpu(detect(),limit) {
        auto current=gpu.use();
        gpu.initTables();
        mat1=gpu.kernel("mat1");mat4=gpu.kernel("mat4");
        q81=gpu.kernel("q8_1row");q84=gpu.kernel("q8_4row");glu=gpu.kernel("glu");
        q88=gpu.kernel("q8_8row");mma=gpu.kernel("q8_prefill");
        q4k1=gpu.kernel("q4k_1row");q4k4=gpu.kernel("q4k_4row");
        q6k1=gpu.kernel("q6k_1row");q6k4=gpu.kernel("q6k_4row");
    }
    void multiply(const Tensor &t,Ptr in,Ptr out,int n,Ptr bias=0,Ptr experts=0,bool indirect=false) {
        const bool packed=!rawLayer && packedQ8(t);
        if(!experts && packed && n>=9 && n<=16 && t.rows%8==0) {
            gpu.run(mma,t.rows/8,1,gpu.address(t),in,out,bias,t.rows,t.cols,int(t.stride),n);
            usedMma=true;
            return;
        }
        int tile=n==1 || experts?1:packed && n>4?8:4;
        Handle fn=packed?(tile==8?q88:tile==4?q84:q81):(tile==4?mat4:mat1);
        if(t.type==Q4_K) fn=tile==4?q4k4:q4k1;
        if(t.type==Q6_K) fn=tile==4?q6k4:q6k1;
        gpu.run(fn,warps(t.rows),(n+tile-1)/tile,indirect?Ptr(0):gpu.address(t),in,out,bias,experts,
                t.rows,t.cols,int(t.stride),t.type,n);
    }
    void ffn(const Tensor &a,const Tensor &b,const Tensor &down,Ptr in,Ptr out,Ptr gate,Ptr up,
             int n,bool gelu,Ptr experts=0,bool indirect=false) {
        const auto step=indirect?n*sizeof(Ptr):0;
        multiply(a,in,gate,n,0,experts,indirect);
        multiply(b,in,up,n,0,experts+step,indirect);
        gpu.run(glu,threads(n*a.rows),1,gate,up,n*a.rows,int(gelu));
        multiply(down,gate,out,n,0,experts+2*step,indirect);
    }
};

struct Routing {
    ExpertPager pager;
    Handle route=nullptr,expand=nullptr,mix=nullptr;
    Ptr router=0,ids=0,weights=0,jobs=0,shared=0;
    void init(Gpu &gpu,int batch,int dim,int experts,int used,bool hasShared) {
        route=gpu.kernel("route");expand=gpu.kernel("expandRows");mix=gpu.kernel("mixExperts");
        router=gpu.reserve(4ull*batch*experts);
        ids=gpu.reserve(4ull*batch*used);
        weights=gpu.reserve(4ull*batch*used);
        jobs=gpu.reserve(4ull*batch*dim*used);
        if(hasShared) shared=gpu.reserve(4ull*batch);
    }
    void load(Gpu &gpu,const Layer &l,bool paged) {
        for(auto t:{&l.gate,&l.up,&l.down}) {
            check(supported(t->type),std::string("CUDA 尚未适配 ")+typeName(t->type));
            if(!paged) gpu.load(*t);
        }
    }
    void compute(Ops &ops,int index,const Layer &l,Ptr in,Ptr out,Ptr gate,Ptr up,int n,int used,bool renorm,bool gelu) {
        int dim=l.gate.cols;
        ops.multiply(l.router,in,router,n);
        ops.gpu.run(route,warps(n),1,router,ids,weights,l.gate.planes,used,int(renorm),n);
        auto selected=pager?pager.bind(ops.gpu,index,l,ids,n*used):ids;
        ops.gpu.run(expand,threads(dim),n*used,in,jobs,dim,used);
        ops.ffn(l.gate,l.up,l.down,jobs,jobs,gate,up,n*used,gelu,selected,bool(pager));
        if(shared) {
            ops.multiply(l.sharedRouter,in,shared,n);
            ops.ffn(l.sharedGate,l.sharedUp,l.sharedDown,in,out,gate,up,n,gelu);
        }
        ops.gpu.run(mix,threads(dim),n,jobs,weights,shared,out,dim,used);
    }
};

class Graph final:public DenseGpu,private Ops {
    const Weights &w;
    int batch,first,end,capacity=0;
    Ptr position=0,ids=0,x=0,y=0,q=0,k=0,v=0,a=0,delta=0,gate=0,up=0,angles=0,scores=0,logits=0;
    Handle embed=nullptr,rms=nullptr,add=nullptr,cap=nullptr,rotary=nullptr;
    Handle dot=nullptr,softmax=nullptr,weighted=nullptr;
    std::vector<Ptr> keys,values;
    Floats freq,hostAngles;
    Routing routing;
    WeightStream *paging=nullptr;
    static constexpr size_t tileSize=4ull<<20;

    void initLayerArena() {
        size_t largest=0;
        auto aligned=[](const Tensor &t){return (t.bytes()+63)&~size_t(63);};
        for(int i=paging->residentEnd;i<end;i++) {
            size_t size=0;
            w.blocks[i].shared([&](const Tensor &t) {
                check(supported(t.type),std::string("CUDA 尚未适配 ")+typeName(t.type));
                size+=aligned(t);
            });
            largest=std::max(largest,size);
        }
        Ptr arena=gpu.reserve(largest);
        for(int i=paging->residentEnd;i<end;i++) {
            Ptr dst=arena;
            w.blocks[i].shared([&](const Tensor &t){gpu.stage(t,dst);dst+=aligned(t);});
        }
        gpu.initUploads(std::min(largest,tileSize));
    }
    void stageLayer(const Layer &layer) {
        // These copies and kernels are ordered on one CUDA stream, so an
        // arena cannot be reused before its previous consumer has finished.
        layer.shared([&](const Tensor &t) {
            Ptr dest=gpu.address(t);
            for(size_t off=0;off<t.bytes();off+=tileSize) {
                if(paging->cancel.load(std::memory_order_relaxed)) throw Cancelled{};
                size_t size=std::min(tileSize,t.bytes()-off);
                gpu.uploadPlane(dest+off,t.data+off,size);
                paging->stats.layerUploadBytes+=size;
            }
        });
    }

    void norm(Ptr src,const Tensor &scale,Ptr dst,int n) {
        gpu.run(rms,warps(n),1,src,gpu.address(scale),dst,w.dim,w.epsilon,n);
    }
    void residual(const Tensor &scale,int n) {
        if(scale.data) norm(delta,scale,delta,n);
        gpu.run(add,threads(n*w.dim),1,x,delta,n*w.dim);
    }
    void compute(int n,int pos,const int *input,bool predict) {
        check(n>0 && n<=batch && pos>=0 && pos<=capacity-n,"CUDA 输入范围无效");
        std::memcpy(hostAngles.data(),&pos,4);
        if(!first) {
            for(int i=0;i<n;i++) check(input[i]>=0 && input[i]<w.vocabSize,"无效 token");
            std::memcpy(hostAngles.data()+1,input,4*n);
        }
        for(int local=0;local<=(w.window>0);local++)
            for(int s=0;s<n;s++) for(int j=0;j<w.rot/2;j++) {
                float theta=float(pos+s)*freq[local*w.rot/2+j];
                int at=batch+1+(local*n+s)*w.rot+j;
                hostAngles[at]=std::cos(theta);
                hostAngles[at+w.rot/2]=std::sin(theta);
            }
        gpu.upload(position,hostAngles.data(),4ull*(batch+1+(1+(w.window>0))*n*w.rot));
        int slot=n==1?(predict?0:1):n==16 && !predict?2:-1;
        gpu.commands(paging?-1:slot,[&]{
            if(!first) gpu.run(embed,threads(w.dim),n,gpu.address(w.embed),ids,x,w.dim,
                               int(w.embed.stride),w.embed.type,w.embedScale);
            layers(n);
            if(predict) project(x+4ull*(n-1)*w.dim);
        });
    }
    void layers(int n) {
        for(int i=first;i<end;i++) {
            const auto &l=w.blocks[i];
            rawLayer=paging && i>=paging->residentEnd;
            if(rawLayer) stageLayer(l);
            norm(x,l.attNorm,y,n);
            multiply(l.q,y,q,n,gpu.address(l.qBias));
            multiply(l.k,y,k,n,gpu.address(l.kBias));
            multiply(l.v,y,v,n,gpu.address(l.vBias));
            bool local=w.local(i);
            auto key=keys[i-first],value=values[i-first];
            gpu.run(rotary,warps(w.heads+w.kvHeads),n,q,k,v,key,value,gpu.address(l.qNorm),
                    gpu.address(l.kNorm),angles+(local?4ull*n*w.rot:0),w.heads,w.kvHeads,w.head,
                    w.rot,int(w.interleaved),w.epsilon,position);
            int window=local?w.window:0;
            int workers=std::min({capacity,window?window:capacity,n==1?512:128});
            gpu.run(dot,warps(workers),n*w.heads,q,key,scores,w.heads,w.kvHeads,w.head,position,capacity,window,
                    w.attentionScale,w.attCap);
            gpu.run(softmax,warps(n*w.heads),1,scores,w.heads,position,capacity,window,n*w.heads);
            gpu.run(weighted,threads(w.head),n*w.heads,scores,value,a,w.heads,w.kvHeads,w.head,position,capacity,window);
            multiply(l.out,a,delta,n,gpu.address(l.outBias));
            residual(l.postAtt,n);
            norm(x,l.ffnNorm,y,n);
            if(w.experts) routing.compute(*this,i,l,y,delta,gate,up,n,w.used,w.renormalize,w.gelu);
            else ffn(l.gate,l.up,l.down,y,delta,gate,up,n,w.gelu);
            residual(l.postFfn,n);
        }
        rawLayer=false;
    }
    void project(Ptr src) {
        norm(src,w.norm,y,1);
        multiply(w.output,y,logits,1);
        if(w.logitsCap) gpu.run(cap,threads(w.vocabSize),1,logits,w.vocabSize,w.logitsCap);
    }
public:
    Graph(const Weights &model,int context,int b,uint64_t limit,int cut,bool suffix,WeightStream *stream):
        Ops(limit),w(model),batch(b),first(suffix?cut:0),end(cut && !suffix?cut:w.layers),paging(stream) {
        auto current=gpu.use();
        embed=gpu.kernel("embed");rms=gpu.kernel("rms");add=gpu.kernel("add");cap=gpu.kernel("cap");
        rotary=gpu.kernel("rotary");dot=gpu.kernel("scores");softmax=gpu.kernel("probabilities");
        weighted=gpu.kernel("weighted");
        if(!first) {
            gpu.load(w.embed);gpu.load(w.norm);gpu.load(w.output);
            logits=gpu.reserve(4ull*w.vocabSize);
        }
        if(w.experts) routing.init(gpu,b,w.dim,w.experts,w.used,w.sharedHidden!=0);
        if(stream && !w.experts) initLayerArena();
        for(int i=first;i<(stream?stream->residentEnd:end);i++) {
            w.blocks[i].shared([&](const Tensor &t){gpu.load(t);});
            if(w.experts) routing.load(gpu,w.blocks[i],stream!=nullptr);
        }
        auto rows=[&](int width) {return gpu.reserve(4ull*b*width);};
        x=rows(w.dim);y=rows(w.dim);delta=rows(w.dim);
        q=rows(w.qDim());k=rows(w.kvDim());v=rows(w.kvDim());a=rows(w.qDim());
        int ff=std::max(w.sharedHidden,std::max(w.used,1)*w.hidden);
        gate=rows(ff);up=rows(ff);
        hostAngles.resize(1+b+size_t(2)*b*w.rot);
        position=gpu.reserve(hostAngles.size()*4);
        ids=position+4;angles=ids+4ull*b;
        freq.resize(w.rot);
        for(int j=0;j<w.rot/2;j++) {
            float factor=w.frequencies.data?w.frequencies.fp()[j]:1;
            float exponent=-float(j*2)/w.rot;
            freq[j]=std::pow(w.theta,exponent)*w.ropeScale/factor;
            freq[j+w.rot/2]=std::pow(w.localTheta,exponent)*(w.gelu?1.f:w.ropeScale)/factor;
        }
        auto step=4ull*((end-first)*w.kvDim()+w.heads*b);
        size_t working=stream && w.experts?w.maxExpert*std::min(w.experts,b*w.used)+3ull*b*w.used*sizeof(Ptr):0;
        check(working<=gpu.limit-gpu.used,"CUDA 显存不足以调入专家");
        capacity=int(std::min<uint64_t>(context,(gpu.limit-gpu.used-working)/step));
        check(capacity>=64,"CUDA 显存不足以容纳最短 KV 序列");
        scores=gpu.reserve(4ull*capacity*w.heads*b);
        for(int i=first;i<end;i++) {
            keys.push_back(gpu.reserve(2ull*capacity*w.kvDim()));
            values.push_back(gpu.reserve(2ull*capacity*w.kvDim()));
        }
        if(stream && w.experts) routing.pager.init(gpu,*stream,w,first,end,b);
    }
    void run(std::span<const int> input,int pos,float *dest) override {
        auto current=gpu.use();
        compute(int(input.size()),pos,input.data(),dest!=nullptr);
        if(dest) gpu.copy(dest,logits,4ull*w.vocabSize);
        else gpu.sync();
    }
    void front(std::span<const int> input,int pos,float *rows) override {
        auto current=gpu.use();
        compute(int(input.size()),pos,input.data(),false);
        gpu.copy(rows,x,4ull*input.size()*w.dim);
    }
    void back(const float *rows,int n,int pos,float *last) override {
        auto current=gpu.use();
        check(first>0 && n>0 && n<=batch && pos>=0 && pos<=capacity-n,"CUDA 后段输入无效");
        gpu.upload(x,rows,4ull*n*w.dim);
        compute(n,pos,nullptr,false);
        if(last) gpu.copy(last,x+4ull*(n-1)*w.dim,4ull*w.dim);
        else gpu.sync();
    }
    void finishRow(const float *last,float *dest) override {
        auto current=gpu.use();
        check(!first,"后段节点不持有输出层");
        gpu.upload(x,last,4ull*w.dim);
        project(x);
        gpu.copy(dest,logits,4ull*w.vocabSize);
    }
    void clear() override {} // All reads are causal. A reset starts writing at position zero.
    uint64_t bytes() const override {return gpu.used;}
    std::string computePath() const override {
        return "SM "+std::to_string(gpu.device.major)+"."+std::to_string(gpu.device.minor)+
               (usedMma?" · Tensor Core 预填充":" · FP32 累加")+(gpu.graphReady()?" · Graph":"")+
               (routing.pager?" · 每层缓存 "+routing.pager.slots()+"/"+std::to_string(w.experts)+" 个专家"+
                (batch<16?" · 批次上限 "+std::to_string(batch):""):"");
    }
    int activeContext() const override {return capacity;}
    int maxContext() const override {return capacity;}
    void exportPrefix(KvStore &kv,DeltaNet &,int context,int pos,const std::atomic_bool &stop) override {
        auto current=gpu.use();
        check(pos>=0 && pos<=capacity && context>=pos,"CUDA 缓存范围无效");
        auto bytes=2ull*w.kvDim();
        size_t size=bytes*pos;
        std::vector<byte> tile(std::min<size_t>(4ull<<20,size));
        for(int i=0;i<end-first;i++) for(int part=0;part<2;part++)
            for(size_t off=0;off<size;off+=tile.size()) {
                if(stop.load(std::memory_order_relaxed)) throw Cancelled{};
                size_t n=std::min(tile.size(),size-off);
                gpu.copy(tile.data(),(part?values[i]:keys[i])+off,n);
                kv.put((2*i+part)*bytes*context+off,tile.data(),n);
            }
    }
};
} // namespace

std::unique_ptr<DenseGpu> create(const Weights &w,int context,int batch,uint64_t limit,int cut,bool suffix,WeightStream *stream) {
    check(!w.interval && w.layers==w.kvLayers,"CUDA 暂不支持此注意力结构");
    check(batch*w.heads<65536,"CUDA 注意力头数量超出范围");
    return std::make_unique<Graph>(w,context,batch,limit,cut,suffix,stream);
}
} // namespace stella::cuda
