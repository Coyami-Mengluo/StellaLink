#include "graph.h"
#include "tosa.h"

namespace stella::vk {
struct Graph::Impl {
    Context g;
    VkDescriptorSetLayout bindings{};
    VkPipelineLayout layout{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
    VkDataGraphPipelineSessionARM session{};
    VkDescriptorPool descriptorPool{};
    VkDescriptorSet descriptors{};
    VkCommandBuffer cmd{};
    struct Buffer {
        VkTensorARM handle{};
        VkTensorViewARM view{};
        VkTensorDescriptionARM desc{};
        std::array<int64_t,3> shape{};
        Context::Storage memory;
    };
    std::array<Buffer,3> buffers;
    std::vector<Context::Storage> scratch;
    size_t statsIndex=SIZE_MAX;
    PFN_vkDestroyTensorARM destroyTensor{};
    PFN_vkDestroyTensorViewARM destroyView{};
    PFN_vkDestroyDataGraphPipelineSessionARM destroySession{};
    ~Impl() {
        if(!g.device) return;
        auto d=g.device;
        if(cmd) vkFreeCommandBuffers(d,g.pool,1,&cmd);
        if(descriptorPool) vkDestroyDescriptorPool(d,descriptorPool,nullptr);
        if(session) destroySession(d,session,nullptr);
        for(auto &s:scratch) g.destroy(s);
        if(pipeline) vkDestroyPipeline(d,pipeline,nullptr);
        if(shader) vkDestroyShaderModule(d,shader,nullptr);
        if(layout) vkDestroyPipelineLayout(d,layout,nullptr);
        if(bindings) vkDestroyDescriptorSetLayout(d,bindings,nullptr);
        for(auto &b:buffers) {
            if(b.view) destroyView(d,b.view,nullptr);
            if(b.handle) destroyTensor(d,b.handle,nullptr);
            g.destroy(b.memory);
        }
    }
#define PROC(name) g.get<PFN_##name>(#name)
    void createTensor(int idx,int h,int w,bool half,bool integer,int batches) {
        auto d=g.device;
        Buffer &b=buffers[idx];
        VkFormat format=integer?(idx==2?VK_FORMAT_R32_SINT:VK_FORMAT_R8_SINT):
                                (half?VK_FORMAT_R16_SFLOAT:VK_FORMAT_R32_SFLOAT);
        b.shape={batches,h,w};
        b.desc={VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,nullptr,VK_TENSOR_TILING_LINEAR_ARM,format,
                3,b.shape.data(),nullptr,VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM};
        auto tensor=info<VkTensorCreateInfoARM>(VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM);
        tensor.pDescription=&b.desc;tensor.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        result(PROC(vkCreateTensorARM)(d,&tensor,nullptr,&b.handle),"create tensor");
        auto mem=info<VkMemoryRequirements2>(VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2);
        VkTensorMemoryRequirementsInfoARM request{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,nullptr,b.handle};
        PROC(vkGetTensorMemoryRequirementsARM)(d,&request,&mem);
        check(mem.memoryRequirements.size>=uint64_t(h)*w*batches*(integer?(idx==2?4:1):(half?2:4)),"short tensor");
        g.allocate(b.memory,mem.memoryRequirements,true);
        VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,nullptr,b.handle,b.memory.memory,0};
        result(PROC(vkBindTensorMemoryARM)(d,1,&bind),"bind tensor");
        VkTensorViewCreateInfoARM view{VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM,nullptr,0,b.handle,format};
        result(PROC(vkCreateTensorViewARM)(d,&view,nullptr,&b.view),"tensor view");
    }
    void makeDescriptors() {
        VkDescriptorSetLayoutBinding b[3]{};
        for(uint32_t i=0;i<3;i++) b[i]={i,VK_DESCRIPTOR_TYPE_TENSOR_ARM,1,VK_SHADER_STAGE_ALL,nullptr};
        auto l=info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        l.bindingCount=3;l.pBindings=b;
        auto d=g.device;
        result(vkCreateDescriptorSetLayout(d,&l,nullptr,&bindings),"tensor set layout");
        auto pl=info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pl.setLayoutCount=1;pl.pSetLayouts=&bindings;
        result(vkCreatePipelineLayout(d,&pl,nullptr,&layout),"graph layout");
        VkDescriptorPoolSize n{VK_DESCRIPTOR_TYPE_TENSOR_ARM,3};
        auto dp=info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&n;
        result(vkCreateDescriptorPool(d,&dp,nullptr,&descriptorPool),"tensor pool");
        auto da=info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        da.descriptorPool=descriptorPool;da.descriptorSetCount=1;da.pSetLayouts=&bindings;
        result(vkAllocateDescriptorSets(d,&da,&descriptors),"tensor bindings");
        VkWriteDescriptorSet writes[3]{};
        VkWriteDescriptorSetTensorARM tensors[3]{};
        for(uint32_t i=0;i<3;i++) {
            tensors[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM,nullptr,1,&buffers[i].view};
            writes[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,&tensors[i],descriptors,i,0,1,VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                       nullptr,nullptr,nullptr};
        }
        vkUpdateDescriptorSets(d,3,writes,0,nullptr);
    }
    void compile(std::vector<uint32_t> words) {
        shader=g.shader(words.data(),words.size()*sizeof(uint32_t));
        auto mod=info<VkDataGraphPipelineShaderModuleCreateInfoARM>(VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM);
        mod.module=shader;mod.pName="main";
        auto stats=info<VkDataGraphPipelineNeuralStatisticsCreateInfoARM>(VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_NEURAL_STATISTICS_CREATE_INFO_ARM);
        stats.allowNeuralStatistics=true;
        if(g.stats) mod.pNext=&stats;
        VkDataGraphPipelineResourceInfoARM resources[3];
        for(uint32_t i=0;i<3;i++)
            resources[i]={VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM,&buffers[i].desc,0,i,0};
        VkDataGraphPipelineCreateInfoARM pi{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM,&mod,0,layout,3,resources};
        result(PROC(vkCreateDataGraphPipelinesARM)(g.device,nullptr,nullptr,1,&pi,nullptr,&pipeline),"compile TOSA MATMUL");
    }
    void createSession() {
        auto d=g.device;
        auto stat=info<VkDataGraphPipelineSessionNeuralStatisticsCreateInfoARM>(
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_NEURAL_STATISTICS_CREATE_INFO_ARM);
        stat.mode=VK_NEURAL_ACCELERATOR_STATISTICS_MODE_STATISTICS0_ARM;
        VkDataGraphPipelineSessionCreateInfoARM ci{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM,
            g.stats?&stat:nullptr,0,pipeline};
        result(PROC(vkCreateDataGraphPipelineSessionARM)(d,&ci,nullptr,&session),"create graph session");
        VkDataGraphPipelineSessionBindPointRequirementsInfoARM request{
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENTS_INFO_ARM,nullptr,session};
        uint32_t n=0;
        auto query=PROC(vkGetDataGraphPipelineSessionBindPointRequirementsARM);
        result(query(d,&request,&n,nullptr),"count bind points");
        check(n<=64,"Invalid graph resources");
        if(!n) return;
        std::vector<VkDataGraphPipelineSessionBindPointRequirementARM> needs(n);
        for(auto &r:needs) r.sType=VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM;
        result(query(d,&request,&n,needs.data()),"graph resource requirements");
        std::vector<VkBindDataGraphPipelineSessionMemoryInfoARM> bindings;
        for(auto &r:needs) {
            check(r.numObjects<=64 && r.bindPointType==VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM,
                  "Unsupported graph resource type");
            for(uint32_t j=0;j<r.numObjects;j++) {
                VkDataGraphPipelineSessionMemoryRequirementsInfoARM in{
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_MEMORY_REQUIREMENTS_INFO_ARM,nullptr,session,r.bindPoint,j};
                auto out=info<VkMemoryRequirements2>(VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2);
                PROC(vkGetDataGraphPipelineSessionMemoryRequirementsARM)(d,&in,&out);
                bool stats=r.bindPoint==VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_NEURAL_ACCELERATOR_STATISTICS_ARM;
                if(stats) statsIndex=scratch.size();
                auto &s=scratch.emplace_back();
                g.allocate(s,out.memoryRequirements,stats);
                if(stats) std::memset(s.ptr,0,size_t(s.bytes));
                bindings.push_back({VK_STRUCTURE_TYPE_BIND_DATA_GRAPH_PIPELINE_SESSION_MEMORY_INFO_ARM,nullptr,session,
                                    r.bindPoint,j,s.memory,0});
            }
        }
        if(!bindings.empty()) result(PROC(vkBindDataGraphPipelineSessionMemoryARM)(d,uint32_t(bindings.size()),bindings.data()),
                                 "bind graph resources");
    }

    void open(int m,int k,int n,bool half,bool wide,bool stats,uint64_t maxBytes,bool integer,int batches) {
        g.open(true,maxBytes,stats);
        destroySession=PROC(vkDestroyDataGraphPipelineSessionARM);
        destroyTensor=PROC(vkDestroyTensorARM);destroyView=PROC(vkDestroyTensorViewARM);
        createTensor(0,m,k,half,integer,batches);createTensor(1,k,n,half,integer,batches);
        createTensor(2,m,n,half&&!wide,integer,batches);
        makeDescriptors();
        compile(matmulGraph(m,k,n,half,wide,integer,batches));
        createSession();
        cmd=g.begin();
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM,pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM,layout,0,1,&descriptors,0,nullptr);
        PROC(vkCmdDispatchDataGraphARM)(cmd,session,nullptr);
        auto barrier=info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        result(vkEndCommandBuffer(cmd),"record graph");
    }
#undef PROC
};

Graph::Graph():p(std::make_unique<Impl>()){}
Graph::~Graph()=default;
void Graph::open(int m,int k,int n,bool half,bool wide,bool stats,uint64_t maxBytes,bool integer,int batches) {
    check(m>0 && k>0 && n>0 && batches>0,"Bad graph shape");
    p->open(m,k,n,half,wide,stats,maxBytes,integer,batches);
}
bool Graph::statsEnabled() const {return p->g.stats;}
void *Graph::mapped(int i){return p->buffers.at(i).memory.ptr;}
void Graph::submit(){p->g.submit(p->cmd);}
size_t Graph::bytes() const {return p->g.allocated;}
uint64_t Graph::statsBytes() const {return p->statsIndex==SIZE_MAX?0:p->scratch[p->statsIndex].bytes;}
size_t Graph::activeStatsBytes() const {
    if(!statsBytes()) return 0;
    const auto &s=p->scratch[p->statsIndex];
    auto data=static_cast<const byte*>(s.ptr);
    return std::count_if(data,data+s.bytes,[](byte x){return x!=0;});
}
} // namespace
