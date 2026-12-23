#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <vector>

// Build a fully shaped SPIR-V 1.6 graph for TOSA MATMUL. Only the shapes are
// specialized. Both inputs are normal descriptor bindings, no GGUF bytes are
// interpreted as code. Opcodes follow SPV_ARM_graph and SPV_ARM_tensors.
namespace stella::vk {
inline std::vector<uint32_t> matmulGraph(uint32_t m,uint32_t k,uint32_t n,bool half,bool wide,bool integer,uint32_t batches) {
    std::vector<uint32_t> v={0x07230203,0x00010600,0,40,0};
    auto op=[&](uint32_t code,std::initializer_list<uint32_t> operands) {
        v.push_back(code|(uint32_t(operands.size()+1)<<16));
        v.insert(v.end(),operands);
    };
    auto str=[&](uint32_t code,std::initializer_list<uint32_t> begin,
                 const char *s,std::initializer_list<uint32_t> end) {
        size_t len=std::strlen(s),words=(len+4)/4;
        v.push_back(code|(uint32_t(begin.size()+end.size()+words+1)<<16));
        v.insert(v.end(),begin);
        auto i=v.size();v.resize(i+words);
        std::memcpy(v.data()+i,s,len);
        v.insert(v.end(),end);
    };
    op(17,{1}); // Shader
    if(integer) op(17,{39}); // Int8
    else if(half) op(17,{9}); // Float16
    op(17,{4174});op(17,{4191}); // TensorsARM, GraphARM
    str(10,{},"SPV_ARM_tensors",{});
    str(10,{},"SPV_ARM_graph",{});
    str(11,{1},"TOSA.001000.1",{});
    op(14,{0,1}); // Logical GLSL450
    for(uint32_t i=0;i<3;i++) {
        op(71,{30+i,34,0});op(71,{30+i,33,i}); // descriptor set, binding
    }
    op(21,{2,32,0});
    if(integer) {op(21,{3,8,1});op(21,{4,32,1});}
    else op(22,{3,half?16u:32u});
    const uint32_t outputType=integer || (half && wide)?4u:3u;
    if(!integer && outputType!=3) op(22,{4,32});
    op(43,{2,5,0});op(43,{2,6,1});op(43,{2,7,3});
    op(43,{2,8,m});op(43,{2,9,k});op(43,{2,10,n});
    op(43,{3,11,0});
    op(28,{12,2,6});op(28,{13,2,7});
    op(44,{12,14,6});
    op(43,{2,27,batches});
    op(44,{13,15,27,8,9});op(44,{13,16,27,9,10});op(44,{13,17,27,8,10});
    op(4163,{18,3,6,14});op(4163,{19,3,7,15});op(4163,{20,3,7,16});
    op(4163,{21,outputType,7,17});
    for(uint32_t i=0;i<3;i++) op(32,{22+i,0,19+i}); // UniformConstant
    op(44,{18,25,11}); // input zero point
    op(4190,{26,2,19,20,21});
    for(uint32_t i=0;i<3;i++) op(59,{22+i,30+i,0});
    str(4182,{33},"main",{30,31,32});
    op(4183,{26,33});op(4184,{19,34,5});op(4184,{20,35,6});
    op(12,{21,36,1,6,34,35,25,25});
    op(4185,{36,5});op(4186,{});
    return v;
}
}
