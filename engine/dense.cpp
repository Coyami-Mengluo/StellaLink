#include "dense.h"
#include "dense_tables.h"
#include "engine.h"
#include "delta.h"
#include "kv_store.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "vk_context.h"
#include <bit>
#include <cmath>
#include <map>
#include <deque>
#ifdef STELLA_VK_TIMINGS
#include "format_samples.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#endif

namespace stella {
namespace {
using namespace vk;
using U=uint32_t;
constexpr uint32_t shaderCode[]={
#include "stella_dense.spv.h"
};
constexpr uint32_t sharedCode[]={
#include "stella_shared.spv.h"
};
constexpr uint32_t basicCode[]={
#include "stella_basic.spv.h"
};
constexpr uint64_t stagingSize=16ull<<20;
constexpr U scratchHeader=STELLA_TABLES_BEGIN;  // position, IDs and RoPE
enum Operation:U { Embed,Norm,Quant,Linear,Rotate,Scores,Softmax,Values,Merge,
                   Conv,UnitQK,Rates,Delta,GatedNorm,SplitQ,Residual };
struct Params {
    U src=0,dst=0,base=0,cols=0,rows=0,stride=0,aux=0,extra=0;
    U heads=0,kvHeads=0,capacity=0,batch=0;
    float epsilon=0;
    U window=0;
    float scoreScale=1,scoreCap=0,embedScale=1,logitCap=0;
};
static_assert(sizeof(Params)==72);
struct Buffer {
    VkBuffer handle{};
    Context::Storage memory;
    uint64_t size=0;
};
// Reorder the 16 neighboring GGUF groups in a 512-column strip so
// adjacent subgroup lanes read adjacent words. Every quantized byte,
// scale and offset is preserved. Unaligned shapes keep the GGUF layout.
U format(const Tensor &t) {
    if(t.cols%512==0 && (t.type==Q8_0 || t.type==Q4_K || t.type==Q6_K)) return 100+t.type;
    return t.type;
}
template<U kind>
inline void transposeTile(const byte *p,U *out) {
    if constexpr(kind==108) {
        for(int i=0;i<16;i++) {
            std::memcpy(reinterpret_cast<byte*>(out)+2*i,p+34*i,2);
            for(int k=0;k<8;k++) std::memcpy(out+8+16*k+i,p+34*i+2+4*k,4);
        }
    }
    if constexpr(kind==112) {
        for(int b=0;b<2;b++) {
            auto group=p+144*b;
            std::memcpy(out+4*b,group,16);
            for(int k=0;k<8;k+=4) {
#if defined(__aarch64__)
                uint32x4x4_t codes;
                for(int i=0;i<4;i++) codes.val[i]=vreinterpretq_u32_u8(vld1q_u8(group+16+32*i+4*k));
                vst4q_u32(out+8+32*b+4*k,codes);
#else
                for(int i=0;i<4;i++) for(int j=0;j<4;j++)
                    std::memcpy(out+8+32*b+4*(k+j)+i,group+16+32*i+4*(k+j),4);
#endif
            }
        }
    }
    if constexpr(kind==114) {
        for(int b=0;b<2;b++) {
            std::memcpy(reinterpret_cast<byte*>(out)+2*b,p+210*b+208,2);
            std::memcpy(out+1+4*b,p+210*b+192,16);
        }
        for(int k=0;k<8;k+=4) {
#if defined(__aarch64__)
            uint32x4x4_t lo0,lo1,high;
            for(int i=0;i<4;i++) {
                auto group=p+210*(i/2)+4*k;
                auto low=group+64*(i&1);
                lo0.val[i]=vreinterpretq_u32_u8(vld1q_u8(low));
                lo1.val[i]=vreinterpretq_u32_u8(vld1q_u8(low+32));
                high.val[i]=vreinterpretq_u32_u8(vld1q_u8(group+128+32*(i&1)));
            }
            vst4q_u32(out+9+4*k,lo0);
            vst4q_u32(out+41+4*k,lo1);
            vst4q_u32(out+73+4*k,high);
#else
            for(int i=0;i<4;i++) for(int j=0;j<4;j++) {
                auto group=p+210*(i/2)+4*(k+j);
                auto low=group+64*(i&1);
                int offset=4*(k+j)+i;
                std::memcpy(out+9+offset,low,4);
                std::memcpy(out+41+offset,low+32,4);
                std::memcpy(out+73+offset,group+128+32*(i&1),4);
            }
#endif
        }
    }
}
// Process bounded strips in cached host memory. Staging on a unified heap
// may be uncached, so publish completed strips with sequential writes only.
template<U kind>
void repack(const Mapped &file,const Tensor &t,byte *dst,size_t offset,size_t n) {
    constexpr size_t block=kind==108?544:kind==112?288:420;
    constexpr size_t chunk=block*256;
    auto src=std::make_unique_for_overwrite<byte[]>(chunk);
    auto out=std::make_unique_for_overwrite<U[]>(chunk/4);
    size_t until=((offset+n+block-1)/block)*block;
    for(size_t at=offset-offset%block;at<until;at+=chunk) {
        size_t amount=std::min(chunk,until-at);
        file.read(t.data+at,amount,src.get());
        for(size_t i=0;i<amount;i+=block) transposeTile<kind>(src.get()+i,out.get()+i/4);
        size_t first=std::max(offset,at),last=std::min(offset+n,at+amount);
        std::memcpy(dst+(first-offset),reinterpret_cast<byte*>(out.get())+(first-at),last-first);
    }
}
struct Bank {
    Buffer storage;
    VkDescriptorSet set{};
    Buffer kv;
    std::map<const byte*,U> offsets;
    std::vector<const Tensor*> items;
    U at(const Tensor &t) const {return offsets.at(t.data);}
    void add(const Tensor &t) {
        if(offsets.contains(t.data)) return;
        check(denseMatrix(t) || (t.planes==1 && t.type==F32 && t.stride%4==0),
            std::string("全层 Vulkan 尚未适配此权重格式或行对齐 ")+typeName(t.type));
        check(t.bytes()<=UINT32_MAX-storage.size,"Vulkan 层大小越界");
        offsets.emplace(t.data,U(storage.size));
        items.push_back(&t);
        storage.size=(storage.size+t.bytes()+15)&~uint64_t(15);
        check(storage.size<=UINT32_MAX,"Vulkan 层字节地址越界");
    }
};
// The full graph and the independently selectable output head share
// compressed uploads, bounded vocabulary pages and shader specializations.
struct Pipelines {
    U headWidth=128,interleaved=0,gelu=0,rotWidth=128;
    Context ctx;
    VkDescriptorSetLayout bindings{};
    VkPipelineLayout layout{};
    VkDescriptorPool descriptors{};
    VkShaderModule module{};
    std::map<std::array<U,3>,VkPipeline> programs;
    std::vector<Bank> layers;
    Bank shared;
    struct Page {Bank bank; Tensor view; U start=0;};
    std::deque<Page> embedding,head;
    const std::deque<Page> &outputPages() const {return head.empty()?embedding:head;}
    Buffer scratch,io;
    ~Pipelines() {
        if(!ctx.device) return;
        vkDeviceWaitIdle(ctx.device);
        for(auto &[key,p]:programs) if(p) vkDestroyPipeline(ctx.device,p,nullptr);
        if(module) vkDestroyShaderModule(ctx.device,module,nullptr);
        if(descriptors) vkDestroyDescriptorPool(ctx.device,descriptors,nullptr);
        if(layout) vkDestroyPipelineLayout(ctx.device,layout,nullptr);
        if(bindings) vkDestroyDescriptorSetLayout(ctx.device,bindings,nullptr);
        auto release=[&](Buffer &b) {
            if(b.handle) vkDestroyBuffer(ctx.device,b.handle,nullptr);
            ctx.destroy(b.memory);
        };
        for(auto &l:layers) {release(l.storage);release(l.kv);}
        for(auto pages:{&embedding,&head}) for(auto &page:*pages) {
            release(page.bank.storage);release(page.bank.kv);
        }
        release(shared.kv);
        release(shared.storage);release(scratch);release(io);
    }
    void useCache(const Bank &b) {
        VkDescriptorBufferInfo desc{b.kv.handle,0,b.kv.size};
        auto d=info<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        d.dstBinding=2;d.dstSet=b.set;d.pBufferInfo=&desc;
        d.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;d.descriptorCount=1;
        vkUpdateDescriptorSets(ctx.device,1,&d,0,nullptr);
    }
    void allocate(Buffer &b,bool host=false) {
        check(b.size>0 && b.size<=ctx.caps.limits.maxStorageBufferRange,"Vulkan 单缓冲区容量不足");
        auto bi=info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        bi.size=b.size;
        bi.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!host) bi.usage|=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        result(vkCreateBuffer(ctx.device,&bi,nullptr,&b.handle),"dense buffer");
        VkMemoryRequirements need{};
        vkGetBufferMemoryRequirements(ctx.device,b.handle,&need);
        ctx.allocate(b.memory,need,host);
        result(vkBindBufferMemory(ctx.device,b.handle,b.memory.memory,0),"dense memory");
    }
    static void sync(VkCommandBuffer cmd,VkPipelineStageFlags from,VkAccessFlags src,
                     VkPipelineStageFlags to,VkAccessFlags dst) {
        auto m=info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        m.srcAccessMask=src;m.dstAccessMask=dst;
        vkCmdPipelineBarrier(cmd,from,to,0,1,&m,0,nullptr,0,nullptr);
    }
    void finish(VkCommandBuffer cmd) {
        result(vkEndCommandBuffer(cmd),"finish dense command");
        ctx.submit(cmd);
        vkFreeCommandBuffers(ctx.device,ctx.pool,1,&cmd);
    }
    void upload(Bank &b,const Mapped *file) {
        allocate(b.storage);
        auto ai=info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ai.descriptorPool=descriptors;ai.descriptorSetCount=1;ai.pSetLayouts=&bindings;
        result(vkAllocateDescriptorSets(ctx.device,&ai,&b.set),"dense descriptors");
        VkDescriptorBufferInfo desc[2]={{scratch.handle,0,scratch.size},{b.storage.handle,0,b.storage.size}};
        VkWriteDescriptorSet writes[2]{};
        for(U i=0;i<2;i++) {
            auto &d=writes[i];d.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            d.dstBinding=i;d.dstSet=b.set;d.pBufferInfo=desc+i;
            d.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;d.descriptorCount=1;
        }
        vkUpdateDescriptorSets(ctx.device,2,writes,0,nullptr);
        // Read directly into a bounded staging buffer. No second model-sized
        // host allocation, no GPU memory mapping of the weights or KV.
        uint64_t total=b.storage.size;
        for(uint64_t off=0;off<total;off+=io.size) {
            auto amount=std::min(io.size,total-off);
            for(auto t:b.items) {
                uint64_t start=b.at(*t),lo=std::max(off,start),hi=std::min(off+amount,start+t->bytes());
                if(lo<hi) {
                    auto dst=static_cast<byte*>(io.memory.ptr)+(lo-off);
                    switch(file?format(*t):t->type) {
                        case 108:repack<108>(*file,*t,dst,lo-start,hi-lo);break;
                        case 112:repack<112>(*file,*t,dst,lo-start,hi-lo);break;
                        case 114:repack<114>(*file,*t,dst,lo-start,hi-lo);break;
                        default:
                            if(file) file->read(t->data+(lo-start),hi-lo,dst);
                            else std::memcpy(dst,t->data+(lo-start),hi-lo);
                    }
                }
            }
            auto cmd=ctx.begin();
            VkBufferCopy copy{0,off,amount};
            vkCmdCopyBuffer(cmd,io.handle,b.storage.handle,1,&copy);
            sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
            finish(cmd);
        }
        b.items.clear();
    }
    // Copy a single shared set of codebooks, never expand model weights.
    void uploadTables() {
        auto *dst=static_cast<U*>(io.memory.ptr);
        denseTables(dst);
        auto cmd=ctx.begin();
        VkBufferCopy copy{4*scratchHeader,4*scratchHeader,4*(STELLA_TABLES_END-scratchHeader)};
        vkCmdCopyBuffer(cmd,io.handle,scratch.handle,1,&copy);
        sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
        finish(cmd);
    }
    void open(uint64_t limit,Compute mode) {
        ctx.open(false,limit,false,mode);
        auto &limits=ctx.caps.limits;
#ifdef STELLA_VK_TIMINGS
        // Exercise low descriptor limits on a device with larger buffers.
        if(std::getenv("STELLA_GPU_SMALL_BUFFERS"))
            limits.maxStorageBufferRange=std::min(limits.maxStorageBufferRange,128u<<20);
#endif
        check(limits.maxComputeWorkGroupInvocations>=64 && limits.maxComputeWorkGroupSize[0]>=64 &&
              limits.maxComputeSharedMemorySize>=8192,"GPU 计算工作组或共享内存不足");
    }
    void split(const Tensor &t,std::deque<Page> &pages,uint64_t &need) {
        auto &limits=ctx.caps.limits;
        uint64_t bufferRange=limits.maxStorageBufferRange;
        auto pageRows=std::min((bufferRange-15)/t.stride,uint64_t(limits.maxComputeWorkGroupCount[0])*4);
        check(pageRows>0,"Vulkan 缓冲区放不下一行词表");
        for(U i=0;i<U(t.rows);) {
            auto &page=pages.emplace_back();
            page.start=i;
            page.view=t;
            page.view.data+=size_t(i)*t.stride;
            page.view.rows=int(std::min<uint64_t>(t.rows-i,pageRows));
            page.bank.add(page.view);
            need+=page.bank.storage.size;
            i+=page.view.rows;
        }
    }
    void bindResources(U sets) {
        allocate(scratch);allocate(io,true);
        VkDescriptorSetLayoutBinding names[3]{};
        for(U i=0;i<3;i++) {
            names[i].binding=i;names[i].descriptorCount=1;
            names[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            names[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
        }
        auto d=info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        d.bindingCount=3;d.pBindings=names;
        result(vkCreateDescriptorSetLayout(ctx.device,&d,nullptr,&bindings),"dense bindings");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Params)};
        auto l=info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        l.setLayoutCount=1;l.pSetLayouts=&bindings;l.pushConstantRangeCount=1;l.pPushConstantRanges=&range;
        result(vkCreatePipelineLayout(ctx.device,&l,nullptr,&layout),"dense layout");
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3u*sets};
        auto p=info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        p.maxSets=sets;p.poolSizeCount=1;p.pPoolSizes=&size;
        result(vkCreateDescriptorPool(ctx.device,&p,nullptr,&descriptors),"dense pool");
        module=ctx.subgroup16?ctx.shader(shaderCode,sizeof(shaderCode)):
               ctx.integerDot?ctx.shader(sharedCode,sizeof(sharedCode)):ctx.shader(basicCode,sizeof(basicCode));
    }
    void uploadStatic(Bank &b,const Mapped *file) {
        upload(b,file);
        b.kv.size=4;allocate(b.kv);useCache(b);
    }
    VkPipeline program(U op,U kind,U tile) {
        std::array<U,7> spec{op,kind,tile,headWidth,interleaved,gelu,rotWidth};
        auto &pipe=programs[{op,kind,tile}];
        if(pipe) return pipe;
        VkSpecializationMapEntry map[]={{0,0,4},{1,4,4},{2,8,4},{3,12,4},{4,16,4},{5,20,4},{6,24,4}};
        VkSpecializationInfo constants{7,map,sizeof(spec),spec.data()};
        auto sub=info<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>(
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
        sub.requiredSubgroupSize=16;
        auto ci=info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if(ctx.subgroup16) {
            ci.stage.pNext=&sub;
            ci.stage.flags=VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";
        ci.stage.pSpecializationInfo=&constants;ci.layout=layout;
        result(vkCreateComputePipelines(ctx.device,VK_NULL_HANDLE,1,&ci,nullptr,&pipe),"dense pipeline");
        return pipe;
    }
};

// The CPU graph already quantizes a single row. Send these 10 words per
// activation group and read only logits back. In particular the vocabulary
// matrix stays compressed and may span several GPU buffers on mobile drivers.
struct OutputHead final:Projection,private Pipelines {
    U groups=0,rows=0;
    VkCommandBuffer cmd{};
    void prepare(const Tensor &t,uint64_t limit,bool basic) {
        open(limit,basic?Compute::Basic:Compute::Dense);
        uint64_t size=stagingSize;
        split(t,head,size);
        groups=t.cols/32;
        rows=t.rows;
        constexpr U src=(STELLA_TABLES_END+15u)&~15u;
        U dst=src+groups*10;
        scratch.size=4ull*(dst+rows);
        io.size=stagingSize;
        check(4ull*rows<=io.size && 40ull*groups<=io.size && size+scratch.size<=limit,
              "Vulkan 输出层超出可用预算");
        bindResources(U(head.size()));
        for(auto &page:head) uploadStatic(page.bank,nullptr);
        uploadTables();
        cmd=ctx.begin();
        VkBufferCopy input{0,4ull*src,40ull*groups};
        vkCmdCopyBuffer(cmd,io.handle,scratch.handle,1,&input);
        constexpr auto copy=VK_PIPELINE_STAGE_TRANSFER_BIT,compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        sync(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,compute,VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,program(Linear,t.type,1));
        for(const auto &page:head) {
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&page.bank.set,0,nullptr);
            Params p{.src=src,.dst=dst+page.start,.base=page.bank.at(page.view),.cols=U(t.cols),
                     .rows=U(page.view.rows),.stride=U(t.stride),.batch=1};
            vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(cmd,(page.view.rows+3)/4,1,1);
        }
        sync(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT,
             copy,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy output{4ull*dst,0,4ull*rows};
        vkCmdCopyBuffer(cmd,scratch.handle,io.handle,1,&output);
        sync(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        result(vkEndCommandBuffer(cmd),"record output projection");
    }
    void run(std::span<const Act> input,float *out) override {
        check(input.size()==groups,"Vulkan 输出层输入长度错误");
        auto dst=static_cast<U*>(io.memory.ptr);
        for(const auto &a:input) {
            std::memcpy(dst,a.quant,32);
            dst[8]=std::bit_cast<U>(a.scale);
            dst[9]=std::bit_cast<U>(float(a.sum));
            dst+=10;
        }
        ctx.submit(cmd);
        std::memcpy(out,io.memory.ptr,size_t(rows)*4);
    }
    uint64_t bytes() const override {return ctx.allocated;}
    std::string label() const override {
        return ctx.integerDot?"Vulkan 输出层 · INT8 点积":"Vulkan 输出层 · 基础整数";
    }
};

struct Graph final:DenseGpu,private Pipelines {
    const Weights &w;
    const int first,last;
    const bool partition,suffix;
    U cap,maxBatch,committed=0;
#ifdef STELLA_VK_TIMINGS
    VkQueryPool timings{};
    void validate();
    struct Stamp {U index,op,kind;};
    std::vector<Stamp> stamps;
    uint64_t timeMask=0;
#endif
    U x,y,q,k,v,att,delta,gate,up,packed,prob,partials,output;
    U qPair=0,qGate=0,mixed=0,z=0,stateOut=0,alpha=0,beta=0;
    struct Record {
        VkCommandBuffer cmd{};
        U n=0,end=0;
        bool final=false;
    };
    Record one,many,projection;
    explicit Graph(const Weights &model,U context,U batch,int cut,bool worker):
        w(model),first(worker?cut:0),last(cut && !worker?cut:model.layers),
        partition(cut!=0),suffix(worker),cap(context),maxBatch(batch) {
        check(first>=0 && first<last && last<=w.layers && (!worker || cut>0),"Vulkan 分层范围无效");
        headWidth=w.head;interleaved=w.interleaved;gelu=w.gelu;rotWidth=w.rot;
    }
#ifdef STELLA_VK_TIMINGS
    ~Graph() override {
        if(timings && ctx.device) {
            vkDeviceWaitIdle(ctx.device);
            vkDestroyQueryPool(ctx.device,timings,nullptr);
        }
    }
#endif
    uint64_t bytes() const override {return ctx.allocated;}
    std::string computePath() const override {
        std::string mode=ctx.subgroup16?"16 路子组":
            ctx.integerDot?"通用工作组 · INT8 点积":"通用工作组 · 基础整数";
#ifdef _WIN32
        return std::string(ctx.caps.deviceName)+" · "+mode;
#else
        return mode;
#endif
    }
    int activeContext() const override {return int(committed);}
    int maxContext() const override {return int(cap);}
    void exportPrefix(KvStore &kv,DeltaNet &state,int fullContext,int pos,const std::atomic_bool &stop) override;
    void resizeCache(U target,U keep);
    void init(uint64_t limit,bool portable,bool basic) {
        check(w.denseEligible && !w.experts && w.heads%w.kvHeads==0 &&
              w.vocabSize>0 && w.vocabSize<=1048576 && cap>0 && maxBatch<=16,
              "此模型的注意力或权重布局不适用于全层 Vulkan");
        check(uint64_t(w.vocabSize)*4+4096<=stagingSize && uint64_t(w.dim)*maxBatch*4+4096<=stagingSize,
              "Vulkan 暂存空间不足");
        Compute mode=basic?Compute::Basic:portable?Compute::Shared:Compute::Dense;
#ifdef STELLA_VK_TIMINGS
        if(auto v=std::getenv("STELLA_GPU_PORTABLE")) mode=*v=='2'?Compute::Basic:Compute::Shared;
#endif
        open(limit,mode);
        limit=ctx.limit;
        auto &limits=ctx.caps.limits;
        uint64_t bufferRange=limits.maxStorageBufferRange;
        // KV uses one descriptor per layer. At the limit export the live
        // prefix to the CPU store using the normal cache migration path.
        cap=U(std::min({uint64_t(cap),bufferRange/(4*w.kvDim()),uint64_t(limits.maxComputeWorkGroupCount[0])*4}));
        check(cap>=64,"Vulkan 单个 KV 缓冲区空间不足");
        layers.resize(last-first);
        if(!suffix) shared.add(w.norm);
#ifdef STELLA_VK_TIMINGS
        if(std::getenv("STELLA_GPU_FORMATS")) shared.storage.size+=65536;
#endif
        uint64_t need=shared.storage.size+stagingSize;
        if(!suffix) {
            split(w.embed,embedding,need);
            if(w.output.data!=w.embed.data) split(w.output,head,need);
        }
        for(int i=first;i<last;i++) {
            auto &b=layers[i-first];
            w.blocks[i].shared([&](const Tensor &t){b.add(t);});
            need+=b.storage.size;
        }
        // A resize replaces layers one by one. Reserve one extra layer so
        // growth never needs a second copy of the entire attention cache.
        need+=w.stateBytes;
        uint64_t words=(STELLA_TABLES_END+15u)&~15u;
        auto reserve=[&](uint64_t count) {
            check(count<=UINT32_MAX && words+count<=UINT32_MAX/4,"Vulkan 临时空间越界");
            U start=U(words);
            words=(words+count+15)&~uint64_t(15);
            return start;
        };
        x=reserve(maxBatch*w.dim);y=reserve(maxBatch*w.dim);
        q=reserve(maxBatch*w.qDim());k=reserve(maxBatch*w.kvDim());v=reserve(maxBatch*w.kvDim());
        att=reserve(maxBatch*w.qDim());delta=reserve(maxBatch*w.dim);
        gate=reserve(maxBatch*w.hidden);up=reserve(maxBatch*w.hidden);
        if(w.interval) {
            qPair=reserve(maxBatch*2*w.qDim());qGate=reserve(maxBatch*w.qDim());
            mixed=reserve(maxBatch*w.channels());z=reserve(maxBatch*w.inner());
            stateOut=reserve(maxBatch*w.inner());
            alpha=reserve(maxBatch*w.valueGroups);beta=reserve(maxBatch*w.valueGroups);
        }
        packed=reserve(maxBatch*std::max({w.dim,w.qDim(),w.hidden,w.inner()})/32*10);
        partials=reserve(uint64_t(maxBatch)*w.qDim()*std::min(64u,(cap+63)/64));
        output=reserve(suffix?0:w.vocabSize);
        // Mobile drivers can also limit the score matrix independently of
        // a single KV buffer. Reduce the active horizon, not the conversation.
        const uint64_t scratchMax=std::min<uint64_t>(UINT32_MAX,bufferRange);
        const uint64_t scoreStep=4ull*maxBatch*w.heads;
        const uint64_t cacheStep=4ull*w.kvDim()*((partition?last-first:w.kvLayers)+1);
        const uint64_t fixed=words*4+64;
        check(fixed<scratchMax && need+fixed<limit,"Vulkan 临时空间超过设备预算");
        cap=U(std::min({uint64_t(cap),(scratchMax-fixed)/scoreStep,(limit-need-fixed)/(cacheStep+scoreStep)}));
        check(cap>=64,"Vulkan 缓存预算少于 64 个位置");
        need+=cacheStep*cap;
        prob=reserve(uint64_t(maxBatch)*w.heads*cap);
        scratch.size=words*4;io.size=stagingSize;
        check(need+scratch.size<=limit,"全层 Vulkan 需要更多可用内存");
#ifdef STELLA_VK_TIMINGS
        if(std::getenv("STELLA_GPU_TIMING")) {
            U count=0;vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical,&count,nullptr);
            std::vector<VkQueueFamilyProperties> props(count);
            vkGetPhysicalDeviceQueueFamilyProperties(ctx.physical,&count,props.data());
            U bits=props[ctx.family].timestampValidBits;
            printf("GPU timestamp_bits=%u period=%.3fns\n",bits,ctx.caps.limits.timestampPeriod);
            if(bits) {
                timeMask=UINT64_MAX>>(64-bits);
                auto t=info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
                t.queryType=VK_QUERY_TYPE_TIMESTAMP;t.queryCount=32*w.layers+16;
                result(vkCreateQueryPool(ctx.device,&t,nullptr,&timings),"timestamp pool");
            }
        }
#endif
        for(auto &b:layers)
            check(b.storage.size<=ctx.caps.limits.maxStorageBufferRange,"Vulkan 单层空间不足");
        bindResources(U(1+layers.size()+embedding.size()+head.size()));
        if(!suffix) uploadStatic(shared,&w.file);
        for(auto pages:{&embedding,&head}) for(auto &page:*pages) uploadStatic(page.bank,&w.file);
        for(auto &b:layers) upload(b,&w.file);
        resizeCache(std::min(256u,cap),0);
        uploadTables();
#ifdef STELLA_VK_TIMINGS
        if(std::getenv("STELLA_GPU_VALIDATE")) validate();
#endif
        auto *ptr=static_cast<U*>(io.memory.ptr);
        std::fill_n(ptr,scratchHeader,0u);
        for(int i=0;i<w.rot/2;i++) {
            float factor=w.frequencies.data?w.frequencies.fp()[i]:1;
            float power=-float(2*i)/w.rot;
            ptr[32+i]=std::bit_cast<U>(std::pow(w.theta,power)*w.ropeScale/factor);
            ptr[160+i]=std::bit_cast<U>(std::pow(w.localTheta,power)*(w.gelu?1.f:w.ropeScale)/factor);
        }
    }
    VkCommandBuffer record(U n,U end,bool final,bool headOnly);
    void execute(std::span<const int> ids,U n,int pos,const float *external,float *result,bool headOnly);
    void run(std::span<const int> ids,int pos,float *logits) override {
        check(!partition,"需要完整 Vulkan 图");
        execute(ids,U(ids.size()),pos,nullptr,logits,false);
    }
    void front(std::span<const int> ids,int pos,float *rows) override {
        check(partition && !suffix && rows,"需要 Vulkan 前段图");
        execute(ids,U(ids.size()),pos,nullptr,rows,false);
    }
    void back(const float *rows,int count,int pos,float *result) override {
        check(suffix && rows,"需要 Vulkan 后段图");
        execute({},U(count),pos,rows,result,false);
    }
    void finishRow(const float *row,float *logits) override {
        check(partition && !suffix && row && logits,"需要 Vulkan 输出图");
        execute({},1,0,row,logits,true);
    }
    void clear() override;
};

#ifdef STELLA_VK_TIMINGS
#include "dense_probe.inl"
#endif

VkCommandBuffer Graph::record(U n,U end,bool final,bool headOnly) {
    auto cmd=ctx.begin();
#ifdef STELLA_VK_TIMINGS
    if(timings) {
        stamps.clear();
        vkCmdResetQueryPool(cmd,timings,0,32*w.layers+16);
        vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,timings,0);
    }
#endif
    VkBufferCopy input{0,0,4*scratchHeader};
    vkCmdCopyBuffer(cmd,io.handle,scratch.handle,1,&input);
    if(suffix || headOnly) {
        VkBufferCopy hidden{4096,4ull*x,4ull*n*w.dim};
        vkCmdCopyBuffer(cmd,io.handle,scratch.handle,1,&hidden);
    }
    constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr auto read=VK_ACCESS_SHADER_READ_BIT,write=VK_ACCESS_SHADER_WRITE_BIT;
    sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|compute,VK_ACCESS_TRANSFER_WRITE_BIT|write,compute,read|write);
    auto bind=[&](const Bank &b) {
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&b.set,0,nullptr);
    };
    auto barrier=[&](){sync(cmd,compute,write,compute,read|write);};
    U window=0;
    auto dispatch=[&](Operation op,Params params,U groups,U batch,U z=1,U type=8,U tile=1) {
        auto limits=ctx.caps.limits.maxComputeWorkGroupCount;
        check(groups<=limits[0] && batch<=limits[1] && z<=limits[2],"Vulkan 工作组数量超限");
        params.heads=w.heads;params.kvHeads=w.kvHeads;
        params.capacity=cap;params.epsilon=w.epsilon;
        params.window=window;params.scoreScale=w.attentionScale;params.scoreCap=w.attCap;
        params.embedScale=w.embedScale;
        if(!params.batch) params.batch=batch;
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,program(op,type,tile));
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(cmd,groups,batch,z);
#ifdef STELLA_VK_TIMINGS
        if(timings) {
            stamps.push_back({U(stamps.size()+1),op,type});
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,timings,U(stamps.size()));
        }
#endif
    };
    auto quant=[&](U src,U cols,U count,U swish=0,U gated=0) {
        dispatch(Quant,{.src=src,.dst=packed,.cols=cols,.aux=swish,.extra=gated},(cols+127)/128,count);
        barrier();
    };
    auto project=[&](const Bank &b,const Tensor &t,U dst,U count,const Tensor *bias=nullptr,float clip=0) {
        // An eight-token group wins on both measured dense models. Avoid
        // paying for padding a nine-token tail all the way out to sixteen.
        U tile=(count==8 || count>=13)?8:count>=4?4:1;
#ifdef STELLA_VK_TIMINGS
        if(const char *str=std::getenv("STELLA_GPU_TILE")) {
            int size=std::atoi(str);
            if(count>=8 && (size==1 || size==2 || size==4 || size==8 || size==16)) tile=size;
        }
#endif
        dispatch(Linear,{.src=packed,.dst=dst,.base=b.at(t),.cols=U(t.cols),
                         .rows=U(t.rows),.stride=U(t.stride),.extra=bias && bias->data?1+b.at(*bias)/4:0,
                         .batch=count,.logitCap=clip},
                 (t.rows+3)/4,(count+tile-1)/tile,1,format(t),tile);
    };
    auto normalize=[&](const Bank &b,const Tensor &t,U src,U add,U count) {
        dispatch(Norm,{.src=src,.dst=y,.base=b.at(t)/4,.cols=U(w.dim),.aux=add},1,count);
        barrier();
        quant(y,w.dim,count);
    };
    if(!headOnly) for(const auto &page:embedding) {
        bind(page.bank);
        dispatch(Embed,{.dst=x,.base=page.bank.at(page.view),.cols=U(w.dim),.rows=U(page.view.rows),
                        .stride=U(w.embed.stride),.aux=page.start},(w.dim+255)/256,n,1,format(w.embed));
    }
    barrier();
    for(int i=first;!headOnly && i<last;i++) {
        auto &b=layers[i-first];
        auto &l=w.blocks[i];
        bind(b);
        window=w.local(i)?w.window:0;
        normalize(b,l.attNorm,x,i==first?0:delta,n);
        if(l.kvIndex<0) {
            const auto &a=l.linear;
            project(b,a.qkv,mixed,n);project(b,a.z,z,n);
            project(b,a.alpha,alpha,n);project(b,a.beta,beta,n);
            barrier();
            dispatch(Conv,{.src=mixed,.base=b.at(a.conv)/4,.cols=U(w.channels()),.stride=U(w.convWidth),
                           .extra=U(w.inner()*w.stateDim),.batch=n},(w.channels()+63)/64,1);
            dispatch(Rates,{.src=alpha,.base=b.at(a.dt)/4,.cols=U(w.valueGroups),
                            .aux=beta,.extra=b.at(a.a)/4,.batch=n},(n*w.valueGroups+63)/64,1);
            barrier();
            dispatch(UnitQK,{.src=mixed,.cols=U(w.channels()),.rows=U(w.keyGroups)},2*w.keyGroups,n);
            barrier();
            dispatch(Delta,{.src=mixed,.dst=stateOut,.cols=U(w.channels()),.rows=U(w.keyGroups),
                            .stride=U(w.valueGroups),.aux=alpha,.extra=beta,.batch=n},w.inner()/4,1);
            barrier();
            dispatch(GatedNorm,{.src=stateOut,.base=b.at(a.norm)/4,.cols=U(w.valueGroups),.aux=z},w.valueGroups,n);
            barrier();
            quant(stateOut,w.inner(),n);
            project(b,a.out,delta,n);
        } else {
            project(b,l.q,w.interval?qPair:q,n,&l.qBias);project(b,l.k,k,n,&l.kBias);project(b,l.v,v,n,&l.vBias);
            barrier();
            if(w.interval) {
                dispatch(SplitQ,{.src=qPair,.dst=q,.cols=U(w.qDim()),.aux=qGate},(w.qDim()+63)/64,n);
                barrier();
            }
            dispatch(Rotate,{.src=q,.base=l.qNorm.data?1+b.at(l.qNorm)/4:0,.stride=v,
                             .aux=k,.extra=l.kNorm.data?1+b.at(l.kNorm)/4:0},w.heads+w.kvHeads,n);
            barrier();
            U queries=n>=8?8:n>=4?4:1;
            U splitWidth=n>=8?128:64;
#ifdef STELLA_VK_TIMINGS
            if(n>=8) {
                if(const char *t=std::getenv("STELLA_ATTN_TILE")) {
                    int k=std::atoi(t);
                    if(k==1 || k==4 || k==8 || k==16) queries=k;
                }
                if(const char *t=std::getenv("STELLA_ATTN_SPLIT")) {
                    int k=std::atoi(t);
                    if(k>=64 && k<=2048) splitWidth=k;
                }
            }
#endif
            U groups=(n+queries-1)/queries;
            U parts=end<=256?1:std::min(64u,(end+splitWidth-1)/splitWidth);
            dispatch(Scores,{.src=q,.dst=prob,.batch=n},(end+3)/4,groups,w.heads,8,queries);
            barrier();
            dispatch(Softmax,{.src=prob},w.heads,n);
            barrier();
            U tiles=w.heads*((w.head+127)/128);
            dispatch(Values,{.src=prob,.dst=parts==1?att:partials,.stride=parts,.batch=n},
                     tiles,groups,parts,8,queries);
            barrier();
            if(parts>1) {
                dispatch(Merge,{.src=partials,.dst=att,.stride=parts},tiles,n);
                barrier();
            }
            quant(att,w.qDim(),n,0,qGate);
            project(b,l.out,delta,n,&l.outBias);
        }
        barrier();
        auto post=[&](const Tensor &t) {
            if(t.data) {
                dispatch(Norm,{.src=delta,.dst=delta,.base=b.at(t)/4,.cols=U(w.dim)},1,n);
                barrier();
            }
        };
        post(l.postAtt);
        normalize(b,l.ffnNorm,x,delta,n);
        project(b,l.gate,gate,n);project(b,l.up,up,n);
        barrier();
        quant(gate,w.hidden,n,up);
        project(b,l.down,delta,n);
        barrier();
        post(l.postFfn);
    }
    if(final) {
        VkBufferCopy out{4ull*output,4096,4ull*w.vocabSize};
        if(partition && !headOnly) {
            U skip=suffix?(n-1)*w.dim:0;
            U rows=suffix?1:n;
            dispatch(Residual,{.src=x+skip,.cols=U(w.dim),.aux=delta+skip},(w.dim+63)/64,rows);
            out={4ull*(x+skip),4096,4ull*rows*w.dim};
        } else {
            bind(shared);
            normalize(shared,w.norm,x+(n-1)*w.dim,headOnly?0:delta+(n-1)*w.dim,1);
            for(const auto &page:outputPages()) {
                bind(page.bank);
                project(page.bank,page.view,output+page.start,1,nullptr,w.logitsCap);
            }
        }
        sync(cmd,compute,write,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        vkCmdCopyBuffer(cmd,scratch.handle,io.handle,1,&out);
        sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
             VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    }
    result(vkEndCommandBuffer(cmd),"record dense graph");
    return cmd;
}

void Graph::execute(std::span<const int> tokens,U n,int pos,const float *external,float *logits,bool headOnly) {
    check(n>0 && n<=maxBatch && pos>=0 && uint64_t(pos)+n<=cap,"Vulkan 输入范围无效");
    if(U(pos)+n>committed) {
        U next=std::max(U(pos)+n,committed+std::min(1024u,committed));
        resizeCache(std::min(cap,next),U(pos));
    }
    auto *header=static_cast<U*>(io.memory.ptr);
    header[0]=pos;
    if(external) std::memcpy(header+1024,external,4ull*n*w.dim);
    else for(size_t j=0;j<n;j++) {
        check(tokens[j]>=0 && tokens[j]<w.vocabSize,"Vulkan token 超出词表");
        header[j+1]=tokens[j];
    }
    // Reuse recorded commands during decode. Only the indexed attention
    // grid grows, in blocks of 64 positions; the shader masks its tail.
    auto &item=headOnly?projection:n==1?one:many;
#ifdef STELLA_VK_TIMINGS
    if(timings && item.cmd) {
        vkFreeCommandBuffers(ctx.device,ctx.pool,1,&item.cmd);
        item={};
    }
#endif
    U end=std::min(cap,(pos+n+63u)&~63u);
    if(!item.cmd || item.n!=n || item.end!=end || item.final!=bool(logits)) {
        if(item.cmd) vkFreeCommandBuffers(ctx.device,ctx.pool,1,&item.cmd);
        item={};
        item={record(n,end,logits!=nullptr,headOnly),n,end,logits!=nullptr};
    }
#ifdef STELLA_VK_TIMINGS
    auto start=std::chrono::steady_clock::now();
#endif
    ctx.submit(item.cmd);
#ifdef STELLA_VK_TIMINGS
    if(timings) {
        printf("submit=%.3fms ",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
        std::vector<uint64_t> t(stamps.size()+1);
        result(vkGetQueryPoolResults(ctx.device,timings,0,t.size(),t.size()*8,t.data(),8,
               VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT),"timestamp results");
        std::map<U,double> times;
        for(auto &s:stamps) times[s.op*100+(s.op==Linear?s.kind:0)]+=
            ((t[s.index]-t[s.index-1])&timeMask)*ctx.caps.limits.timestampPeriod/1e6;
        printf("step pos=%d n=%u total=%.3fms",pos,n,((t.back()-t.front())&timeMask)*ctx.caps.limits.timestampPeriod/1e6);
        for(auto [k,ms]:times) printf(" %u=%.3f",k,ms);
        puts("");
    }
#endif
    if(logits) {
#ifdef STELLA_VK_TIMINGS
        start=std::chrono::steady_clock::now();
#endif
        size_t count=partition && !headOnly?size_t(suffix?1:n)*w.dim:size_t(w.vocabSize);
        std::memcpy(logits,header+1024,count*4);
#ifdef STELLA_VK_TIMINGS
        if(timings) printf("readback=%.3fms\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
#endif
        for(size_t i=0;i<count;i++) check(std::isfinite(logits[i]),"Vulkan 输出非有限值");
    }
}


void Graph::resizeCache(U target,U keep) {
    check(target>0 && target<=cap && keep<=committed && keep<=target,"GPU KV 扩容参数无效");
    for(auto *r:{&one,&many}) {
        if(r->cmd) vkFreeCommandBuffers(ctx.device,ctx.pool,1,&r->cmd);
        *r={};
    }
    const size_t step=4ull*w.kvDim();
    for(int i=first;i<last;i++) {
        auto &layer=layers[i-first];
        if(w.blocks[i].kvIndex<0) {
            if(!layer.kv.handle) {
                layer.kv.size=4ull*(uint64_t(w.inner())*w.stateDim+uint64_t(w.channels())*(w.convWidth-1));
                allocate(layer.kv);
                useCache(layer);
            }
            continue;
        }
        Buffer next{};
        next.size=target*step;
        try {
            allocate(next);
            if(keep) {
                auto cmd=ctx.begin();
                sync(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
                VkBufferCopy copy{0,0,keep*step};
                vkCmdCopyBuffer(cmd,layer.kv.handle,next.handle,1,&copy);
                sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
                finish(cmd);
            }
        } catch(...) {
            if(next.handle) vkDestroyBuffer(ctx.device,next.handle,nullptr);
            ctx.destroy(next.memory);
            throw;
        }
        if(layer.kv.handle) vkDestroyBuffer(ctx.device,layer.kv.handle,nullptr);
        ctx.destroy(layer.kv.memory);
        layer.kv=next;
        useCache(layer);
    }
    committed=target;
}

// Copy only completed tokens when the prefix outgrows the GPU budget. Each
// device head stores RoPE pairs of K followed by split-half V pairs. The
// CPU store is layer-major with separate contiguous K and V planes.
void Graph::exportPrefix(KvStore &kv,DeltaNet &state,int fullContext,int pos,const std::atomic_bool &stop) {
    check(pos>=0 && U(pos)<=committed && pos<=fullContext,"GPU KV 迁移范围异常");
    if(!pos) return;
    const size_t row=w.kvDim()*sizeof(Half),plane=row*fullContext;
    const size_t chunk=std::min<size_t>(pos,(io.size-4096)/(2*row));
    check(chunk>0,"GPU KV 行过大");
    std::vector<Half> dest(chunk*w.kvDim());
    for(int l=first;l<last;l++) {
        // No command using the old layer is submitted after export. Free
        // each finished device slice so RAM migration needs only one spare.
        auto releaseCache=[&] {
            auto &b=layers[l-first].kv;
            vkDestroyBuffer(ctx.device,b.handle,nullptr);
            ctx.destroy(b.memory);
            b={};
        };
        auto index=w.blocks[l].kvIndex-first;
        if(index<0) {
            size_t offset=0;
            for(auto destState:{state.matrix(l),state.history(l)}) {
                size_t remaining=destState.size_bytes();
                auto *out=reinterpret_cast<byte*>(destState.data());
                while(remaining) {
                    if(stop.load(std::memory_order_relaxed)) throw Cancelled{};
                    size_t n=std::min<size_t>(remaining,io.size-4096);
                    auto cmd=ctx.begin();
                    sync(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
                    VkBufferCopy copy{offset,4096,n};
                    vkCmdCopyBuffer(cmd,layers[l-first].kv.handle,io.handle,1,&copy);
                    sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
                    finish(cmd);
                    std::memcpy(out,static_cast<byte*>(io.memory.ptr)+4096,n);
                    remaining-=n;out+=n;offset+=n;
                }
            }
            releaseCache();
            continue;
        }
        for(size_t at=0;at<size_t(pos);at+=chunk) {
            if(stop.load(std::memory_order_relaxed)) throw Cancelled{};
            const size_t n=std::min(chunk,pos-at);
            auto cmd=ctx.begin();
            sync(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy copy{2*row*at,4096,2*row*n};
            vkCmdCopyBuffer(cmd,layers[l-first].kv.handle,io.handle,1,&copy);
            sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            finish(cmd);
            auto pairs=static_cast<const U*>(io.memory.ptr)+1024;
            for(size_t part=0;part<2;part++) {
                for(size_t h=0;h<n*w.kvHeads;h++) {
                    const bool adjacent=part==0 && w.interleaved;
                    for(int i=0;i<w.head/2;i++) {
                        auto pair=pairs[w.head*h+w.head/2*part+i];
                        const int rotated=part==0?w.rot:w.head;
                        const int lo=adjacent?2*i:(i<rotated/2?i:i+rotated/2);
                        const int hi=adjacent?2*i+1:i+(i<rotated/2?rotated:w.head)/2;
                        dest[w.head*h+lo]=Half(pair);
                        dest[w.head*h+hi]=Half(pair>>16);
                    }
                }
                kv.put((2*index+part)*plane+at*row,dest.data(),n*row);
            }
        }
        releaseCache();
    }
}

void Graph::clear() {
    // This is outside the generation path. Erase only per-conversation data.
    if(committed>256) resizeCache(256,0);
    auto cmd=ctx.begin();
    for(auto &b:layers) vkCmdFillBuffer(cmd,b.kv.handle,0,VK_WHOLE_SIZE,0);
    vkCmdFillBuffer(cmd,scratch.handle,0,4*scratchHeader,0);
    vkCmdFillBuffer(cmd,scratch.handle,4*STELLA_TABLES_END,VK_WHOLE_SIZE,0);
    sync(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    finish(cmd);
    std::memset(io.memory.ptr,0,17*4);
    std::memset(static_cast<byte*>(io.memory.ptr)+4096,0,4ull*std::max<U>(w.vocabSize,maxBatch*w.dim));
}
} // namespace

std::unique_ptr<Projection> vulkanHead(const Tensor &t,uint64_t budget,bool basic) {
    auto result=std::make_unique<OutputHead>();
    result->prepare(t,budget,basic);
    return result;
}

std::unique_ptr<DenseGpu> DenseGpu::create(const Weights &w,int context,int batch,uint64_t limit,
                                           bool portable,bool basic,int cut,bool suffix) {
    auto graph=std::make_unique<Graph>(w,context,batch,cut,suffix);
    graph->init(limit,portable,basic);
    return graph;
}
} // namespace stella
