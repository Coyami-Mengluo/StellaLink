#pragma once
#include "cache.h"
#include "kv_store.h"
#include <array>

namespace stella::deep {
// A single explicitly validated text profile. Never infer an architecture from a file name.
constexpr int D=5120, H=4, StreamSize=D*H, M=2304, N=384, K=6, V=129280,
              Blocks=40, Heads=64, Head=512, Window=128, Limit=1048576, Group=4096,
              IndexHeads=32, IndexDim=128, TopK=512, CandidateBlocks=2048, CandidateSize=8;
// Three shared sources compress pairs. The fourth keeps one latent per position.
constexpr uint64_t BytesPerToken=5*(Head+IndexDim)*sizeof(float)/2;
constexpr float Eps=1e-20f, HcEps=1e-6f;
using Matrix=ExpertSource::Matrix;
// Only shared weights need mapped views. Experts, token embeddings and the
// 110 GB lookup table are addressed by 64-bit file offsets and never mapped.
struct View {
    void *start=nullptr;
    size_t length=0;
    const byte *data=nullptr;
    explicit View(const Matrix &m);
    View(const View &)=delete;
    ~View();
    void release() const;
};
struct Connection { Tensor fn,scale,base; };
struct Block {
    Connection att,ffn;
    Tensor attNorm,qA,qNorm,qB,kv,kvNorm,sinks,oA,oB;
    Tensor ffnNorm,router,bias,gate,up,down;
    Tensor lookup,lookupGate,compress,compressGate,compressNorm;
    Tensor indexK,indexKnorm,indexQ,indexProj;
    float clamp=0,sharedClamp=0;
    int ratio=0,source=-1,engram=-1;
    std::vector<const View*> views;
    void release() const { for(auto v:views) v->release(); }
};
enum class Open { Runtime, Inspect, FirstLayer, IndexPreview, AttentionProbe };
struct Archive {
    std::vector<std::unique_ptr<Mapped>> files;
    std::vector<std::unique_ptr<View>> views;
    const View *headView=nullptr;
    std::unordered_map<std::string,Matrix> tensors;
    std::unordered_map<std::string,std::vector<uint64_t>> arrays;
    std::vector<float> clamps,sharedClamps;
    std::vector<Block> layers;
    std::vector<ExpertSource> sources;
    Matrix table{},embedding{};
    Tensor norm,head;
    VocabData vocab;
    uint64_t fileBytes=0;
    explicit Archive(std::span<const int> fds,Open mode=Open::Runtime);
    Archive(Bytes prefix,size_t total);
private:
    void bind(Open mode);
    void parse(int index,Open mode);
};
struct Mix {
    std::array<float,H> pre{},post{};
    float comb[H][H]{};
};
struct Route {
    std::array<int,K> ids{};
    std::array<float,K> weights{};
};
struct State {
    Floats h=Floats(StreamSize);
    std::array<float,H> pre{1,0,0,0};
    Route route;
    int token=-1;
};
struct Memory {
    Floats window,raw,gate;
};
struct Selection {
    std::vector<int> ids,candidates;
    Floats rows;
};
struct Runner {
    Archive &w;
    Math math;
    ExpertCache cache;
    Usage stats;
    std::atomic_bool &cancel;
    std::array<Memory,Blocks> memory;
    std::array<Selection,16> selection;
    KvStore kv;
    int capacity;
    std::vector<int> prefix;
    void checkpoint() const { if(cancel.load(std::memory_order_relaxed)) throw Cancelled{}; }
    Runner(Archive &a,const Options &o,std::atomic_bool &stop):
        w(a),math(o.threads,o.reference,o.packBatches,o.batchKernel),cache(a.sources,o.cacheMiB),cancel(stop),
        capacity(o.context) {
        check(capacity>=64 && capacity<=Limit,"DeepSeek 上下文超出模型声明范围");
        kv.init(BytesPerToken*capacity,o.kvFd);
    }
    void embed(State &s,int id);
    void block(int index,std::span<State> xs,int pos);
    static void collapse(const State &s,const Tensor &norm,float *out);
    void attention(int index,const float *x,float *y,int pos,int batch);
private:
    Mix connect(const State &s,const Connection &weights);
    static void combine(State &s,const Mix &mix,const float *y);
    void indexPositions(int index,const float *x,const float *qr,int pos,int batch);
    void engram(const Block &b,std::span<State> xs,int pos);
    void experts(int index,std::span<State> xs,const float *x,float *y);
};

constexpr uint64_t WorkingBytes=576ull<<20;
constexpr uint64_t PrefetchBytes=320ull<<20;
constexpr uint64_t SliceMaximum=3ull*3041280;
class TextEngine final: public Session {
    Options opt;
    Archive archive;
    Tokenizer tokenizer;
    Runner runner;
    std::unique_ptr<Pool> readers;
    std::atomic_bool prefetchEnabled=false;
    Floats logits=Floats(V);
    std::unique_ptr<Projection> projection;
    std::vector<Act> packed;
    std::string fallback;
    void runLayer(int layer,std::span<State> states,int pos);
    void abandonPrefix();
    void forward(std::span<const int> tokens,bool predict,const Stream &emit);
public:
    TextEngine(std::span<const int> fds,const Options &options);
    std::vector<int> encode(Bytes text,std::span<const int> cuts) const override;
    Usage generate(const std::vector<int> &prompt,int limit,float temperature,
                   uint32_t seed,const Stream &output,float topP=0.9f) override;
    void clear() override;
    std::string backend() const override;
};
}
