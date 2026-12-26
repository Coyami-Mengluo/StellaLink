#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <span>
#ifdef _WIN32
#include <atomic>
#endif

namespace stella {
using byte = uint8_t;
using Bytes = std::span<const byte>;
using Floats = std::vector<float>;

void check(bool ok, const std::string &message);
// Avoid constructing and often allocating an error string for every
// vocabulary entry, routed expert or tensor on a successful validation.
inline void check(bool ok,const char *message) {
    if(!ok) check(false,std::string(message));
}
struct Mapped {
    int fd = -1;
    const byte *base = nullptr;
    size_t size = 0, mappedSize = 0;
#ifdef _WIN32
    void *direct=nullptr;
    mutable std::atomic<uint64_t> directBytes{0};
    void enableDirect();
    bool readExpert(const uint64_t *offsets,const size_t *sizes,byte *out) const;
#endif
    explicit Mapped(int source,size_t maximumMapping=SIZE_MAX);
    // Borrowed index bytes for remote validation. Payload offsets are
    // checked against the advertised file size but never dereferenced.
    Mapped(Bytes prefix,uint64_t total);
    Mapped(const Mapped &) = delete;
    ~Mapped();
    void read(const byte *address, size_t length, byte *to) const;
    void readAt(uint64_t offset,size_t length,byte *to) const;
    void discard(const byte *address, size_t length) const;
    void dropPages(const byte *address, size_t length) const;
};

enum Type : uint32_t {
#define STELLA_TYPE(name,id,values,bytes,fast) name=id,
#include "tensor_types.def"
#undef STELLA_TYPE
};
struct TypeInfo { Type id; const char *name; int width, bytes; bool fast; };
inline constexpr TypeInfo formats[] = {
#define STELLA_TYPE(name,id,values,bytes,fast) {name,#name,values,bytes,fast},
#include "tensor_types.def"
#undef STELLA_TYPE
};
inline const TypeInfo *format(uint32_t t) {
    for(const auto &f:formats) if(t==f.id) return &f;
    return nullptr;
}
inline const char *typeName(uint32_t t) {
    const auto *f=format(t);
    return f?f->name:"unknown";
}
size_t rowBytes(uint32_t type, int columns);
struct Tensor {
    const byte *data = nullptr;
    uint32_t type = F32;
    int cols = 0, rows = 0, planes = 0;
    size_t stride = 0;
    size_t planeBytes() const { return stride * rows; }
    size_t bytes() const { return planeBytes() * planes; }
    const float *fp() const { return reinterpret_cast<const float *>(data); }
};
// Matrix formats with packed signed-byte weights in dense.comp. Keep the
// selection shared by index preflight and the Vulkan upload path.
inline bool denseMatrix(const Tensor &t) {
    // read16/read32 handle halfword offsets. MXFP4 uses byte reads only.
    if(t.planes!=1 || (t.type!=MXFP4 && t.stride%2)) return false;
    switch(t.type) {
        case Q4_0: case Q4_1: case Q5_0: case Q5_1: case Q8_0: case Q8_1:
        case Q3_K: case Q4_K: case Q5_K: case Q6_K: case Q8_K:
        case IQ2_XXS: case IQ2_XS: case IQ3_XXS: case IQ1_S: case IQ4_NL:
        case IQ3_S: case IQ2_S: case IQ4_XS: case MXFP4:
        case TQ2_0: case Q1_0: case Q2_0: return true;
        default: return false;
    }
}
struct LinearAttention {
    Tensor qkv,z,conv,alpha,beta,dt,a,norm,out;
    template<class F> void shared(F use) const {
        for(auto t:{&qkv,&z,&conv,&alpha,&beta,&dt,&a,&norm,&out})
            if(t->planes==1) use(*t);
    }
};
struct Layer {
    LinearAttention linear;
    int kvIndex=-1;
    Tensor attNorm, q, k, v, out, qNorm, kNorm, ffnNorm, gate, up, down, router;
    Tensor qBias,kBias,vBias,outBias,postAtt,postFfn,sharedGate,sharedUp,sharedDown,sharedRouter;
    size_t expertBytes() const { return gate.planeBytes()+up.planeBytes()+down.planeBytes(); }
    template<class F> void shared(F use) const {
        linear.shared(use);
        for(auto t : {&attNorm,&q,&k,&v,&out,&qNorm,&kNorm,&ffnNorm,&gate,&up,&down,&router,
                      &qBias,&kBias,&vBias,&outBias,&postAtt,&postFfn,&sharedGate,&sharedUp,&sharedDown,&sharedRouter})
            if(t->planes==1) use(*t);
    }
};
// Explicit codes are persisted in the Android model library.
enum class Chat : int { Qwen=0, ChatML=1, Llama3=2, Gemma=3, Phi=4, Inst=5,
                        Zephyr=6, Plain=7, Distill=8, Deep=9, Qwen4=10 };
enum class Split : int { Qwen=0, Llama=1, Gpt=2, Spm=3, Deep=4, Smol=5, Qwen4=6 };
struct VocabData {
    std::vector<std::string> tokens, merges;
    Floats scores;
    std::vector<int> kinds;
    Chat chat=Chat::Qwen;
    Split split=Split::Qwen;
    int eos=-1,bos=-1,unknown=-1;
    bool addBos=false,spacePrefix=false;
};
struct Weights {
    Mapped file;
    std::string name, arch;
    int archId=0,kvLayers=0;
    int interval=0,stateDim=0,convWidth=0,keyGroups=0,valueGroups=0;
    uint64_t stateBytes=0;
    int inner() const {return stateDim*valueGroups;}
    int channels() const {return 2*stateDim*keyGroups+inner();}
    int rot=0,window=0,period=1,sharedHidden=0;
    bool interleaved=false,gelu=false,renormalize=true;
    float embedScale=1,attentionScale=1,attCap=0,logitsCap=0,localTheta=0,ropeScale=1;
    Tensor frequencies;
    std::vector<byte> localLayers;
    bool local(int i) const {return window>0 && (localLayers.empty()?period==1 || (i+1)%period!=0:bool(localLayers[i]));}
    bool denseEligible=true;
    int dim=0, head=0, heads=0, kvHeads=0, layers=0, hidden=0, context=0;
    int experts=0, used=0, vocabSize=0;
    uint32_t dominant=F32;
    uint64_t typeMask=0;
    float epsilon=0, theta=0;
    size_t always=0, maxExpert=0, layerBudget=0;
    VocabData vocab;
    Tensor embed, norm, output;
    std::vector<Layer> blocks;
    explicit Weights(int fd, bool readVocab);
    Weights(Bytes prefix,size_t total);
    void parse(bool readVocab);
    int kvDim() const { return head*kvHeads; }
    int qDim() const { return head*heads; }
    uint64_t kvBytes(int n) const { return uint64_t(n)*kvLayers*kvDim()*4; }
    std::string quant() const;
};
}  // namespace stella
