#pragma once
#include "gguf.h"
#include <atomic>

namespace stella {
class KvStore;
class DeltaNet;
// A batch executes entirely on one compute queue. Only input token IDs,
// sequence position and final logits cross the host boundary.
struct DenseGpu {
    virtual ~DenseGpu()=default;
    virtual void run(std::span<const int> tokens,int pos,float *logits)=0;
    // Split graphs own only their contiguous layers. The coordinator also
    // owns embeddings and the final projection; never send vocabulary logits.
    virtual void front(std::span<const int> tokens,int pos,float *rows)=0;
    virtual void back(const float *rows,int count,int pos,float *last)=0;
    virtual void finishRow(const float *last,float *logits)=0;
    virtual void clear()=0;
    virtual uint64_t bytes() const=0;
    virtual std::string computePath() const=0;
    virtual int activeContext() const=0;
    virtual int maxContext() const=0;
    virtual void exportPrefix(KvStore &kv,DeltaNet &state,int fullContext,int pos,const std::atomic_bool &stop)=0;
    static std::unique_ptr<DenseGpu> create(const Weights &w,int context,int batch,uint64_t limit,
        bool portable=false,bool basic=false,int cut=0,bool suffix=false);
};
} // namespace stella
