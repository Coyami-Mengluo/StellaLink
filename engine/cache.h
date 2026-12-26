#pragma once
#include "gguf.h"
#include "engine.h"
#include <condition_variable>
#include <deque>
#include <future>
#include <list>

namespace stella {
// The matrices for a single expert may cross GGUF shard boundaries.
struct ExpertSource {
    struct Matrix {
        const Mapped *file=nullptr;
        Tensor tensor;
        uint64_t offset=0;
        void readAt(size_t within,size_t bytes,byte *dst) const {
            check(within<=tensor.bytes() && bytes<=tensor.bytes()-within,"权重切片范围无效");
            file->readAt(offset+within,bytes,dst);
        }
    };
    Matrix gate,up,down;
    size_t bytes() const {
        return gate.tensor.planeBytes()+up.tensor.planeBytes()+down.tensor.planeBytes();
    }
};
// One slot holds exactly the three quantized matrices for an expert. Only
// the inference thread modifies recency. Loaders never evict a live buffer.
struct Expert {
#ifdef _WIN32
    // Each byte is overwritten before publication. Avoid clearing several
    // MiB per miss immediately before the read.
    struct Buffer {
        size_t count;
        std::unique_ptr<byte[]> bytes;
        explicit Buffer(size_t n):count(n),bytes(std::make_unique_for_overwrite<byte[]>(n)) {}
        byte *data() const {return bytes.get();}
        size_t size() const {return count;}
    } storage;
#else
    std::vector<byte> storage;
#endif
    Tensor gate,up,down;
    Expert(const ExpertSource &layer,int id) :storage(layer.bytes()) {
        byte *dst=storage.data();
#ifdef _WIN32
        auto *file=layer.gate.file;
        bool ready=false;
        if(file && file->direct && layer.up.file==file && layer.down.file==file) {
            uint64_t offsets[3];
            size_t sizes[3];
            int i=0;
            for(auto m:{&layer.gate,&layer.up,&layer.down}) {
                check(id>=0 && id<m->tensor.planes,"专家索引越界");
                sizes[i]=m->tensor.planeBytes();
                offsets[i]=m->offset+size_t(id)*sizes[i];
                i++;
            }
            ready=file->readExpert(offsets,sizes,dst);
        }
#endif
        auto copy=[&](const ExpertSource::Matrix &m) {
            auto t=m.tensor;
            check(id>=0 && id<t.planes,"专家索引越界");
            size_t bytes=t.planeBytes();
#ifdef _WIN32
            if(!ready)
#endif
                m.readAt(size_t(id)*bytes,bytes,dst);
            t.planes=1; t.data=dst; dst+=bytes;
            return t;
        };
        gate=copy(layer.gate); up=copy(layer.up); down=copy(layer.down);
    }
};
using Slice=std::shared_ptr<Expert>;
class ExpertCache {
    struct Entry { int id; Slice weights; };
    struct Bank {
        size_t capacity;
        std::list<Entry> entries;
        std::vector<uint8_t> pending;
    };
    std::vector<ExpertSource> sources;
    std::vector<Bank> banks;
    std::mutex lock;
    std::condition_variable ready;
    bool closing=false;
    std::deque<std::packaged_task<Slice()>> work;
    std::vector<std::thread> loaders;
    void worker() {
        std::unique_lock guard(lock);
        for(;;) {
            ready.wait(guard,[&]{return closing || !work.empty();});
            if(closing) return;
            auto task=std::move(work.front());
            work.pop_front();
            guard.unlock();
            task();
            guard.lock();
        }
    }
    void shutdown(){
        {std::lock_guard guard(lock);closing=true;}
        ready.notify_all();
        for(auto &t:loaders) if(t.joinable()) t.join();
    }
public:
    size_t allocated=0;
    explicit ExpertCache(const Weights &w,int cacheMiB,int cut=0,bool suffix=false) {
        auto matrix=[&](const Tensor &t) {
            return ExpertSource::Matrix{&w.file,t,size_t(t.data-w.file.base)};
        };
        if(w.experts) for(auto &l:w.blocks)
            sources.push_back({matrix(l.gate),matrix(l.up),matrix(l.down)});
        check(cut>=0 && cut<w.layers && (!suffix || cut>0),"分层位置超出范围");
        start(cacheMiB,suffix?cut:0,cut && !suffix?cut:w.layers);
    }
    ExpertCache(std::vector<ExpertSource> weights,int cacheMiB):sources(std::move(weights)) {
        start(cacheMiB);
    }
private:
    void start(int cacheMiB,int first=0,int end=-1) {
        if(sources.empty()) return;
        if(end<0) end=int(sources.size());
        check(cacheMiB>=0 && first>=0 && first<end && size_t(end)<=sources.size(),"专家缓存区间无效");
        size_t perLayer=(size_t(cacheMiB)<<20)/(end-first);
        banks.resize(sources.size());
        for(int i=first;i<end;i++) {
            auto &l=sources[i];
            banks[i]={std::min<size_t>(l.gate.tensor.planes,perLayer/l.bytes()),{},
                      std::vector<uint8_t>(l.gate.tensor.planes)};
        }
        try {for(int i=0;i<3;i++) loaders.emplace_back([this]{worker();});}
        catch (...) {shutdown();throw;}
    }
public:
    ~ExpertCache(){shutdown();}
#ifdef _WIN32
    // Calibration does not populate the host LRU. Once the partition is
    // known, reserve it for the CPU tail or the CUDA expert working set.
    uint64_t assignHostBudget(int first,int end,uint64_t bytes) {
        if(sources.empty() || first==end) return 0;
        check(!allocated && first>=0 && first<end && size_t(end)<=sources.size(),"专家缓存分配无效");
        uint64_t used=0;
        for(int i=first;i<end;i++) {
            auto &source=sources[i];
            auto &bank=banks[i];
            bank.capacity=std::min<uint64_t>(source.gate.tensor.planes,(bytes-used)/(end-i)/source.bytes());
            used+=bank.capacity*source.bytes();
        }
        return used;
    }
#endif
    // Avoid evicting a cached expert that is needed later in this very
    // batch. If the whole bank is reserved, consume the miss uncached.
    // This preserves accumulation order and the strict cache budget.
    void prepare(int layer,std::span<const int> ids) {
        auto &p=banks[layer].pending;
        std::fill(p.begin(),p.end(),0);
        for(int id:ids) p.at(id)=1;
    }
    struct Ticket {
        int id;
        Slice hit;
        std::future<Slice> pending;
    };
    Ticket request(int layer,int id,Usage &stats) {
        auto &bank=banks[layer];
        bank.pending.at(id)=0;
        ++stats.calls;
        for(auto it=bank.entries.begin();it!=bank.entries.end();++it) {
            if(it->id==id) {
                stats.hits++;
                bank.entries.splice(bank.entries.begin(),bank.entries,it);
                return Ticket{id,it->weights,{}};
            }
        }
        stats.readBytes+=sources[layer].bytes();
        std::packaged_task<Slice()> task([this,layer,id] {
            return std::make_shared<Expert>(sources[layer],id);
        });
        auto pending=task.get_future();
        {std::lock_guard guard(lock);work.emplace_back(std::move(task));}
        ready.notify_one();
        return Ticket{id,nullptr,std::move(pending)};
    }
#ifdef STELLA_CUDA
    // Promotion moves a slice out of the RAM bank. An in-flight hit may
    // have already been evicted by an earlier miss from the same batch.
    Slice promote(int layer,Ticket &t) {
        if(!t.hit) return t.pending.get();
        auto &bank=banks[layer];
        for(auto it=bank.entries.begin();it!=bank.entries.end();++it)
            if(it->weights==t.hit) {
                allocated-=t.hit->storage.size();
                bank.entries.erase(it);
                break;
            }
        return std::move(t.hit);
    }
#endif
    Slice get(int layer,Ticket &t) {
        if(t.hit) return std::move(t.hit);
        Slice result=t.pending.get();
        auto &bank=banks[layer];
        if(bank.capacity) {
            if(bank.entries.size()==bank.capacity) {
                auto victim=bank.entries.end();
                do {
                    if(victim==bank.entries.begin()) return result;
                    --victim;
                } while(bank.pending[victim->id]);
                bank.entries.erase(victim);
            } else allocated+=result->storage.size();
            bank.entries.push_front({t.id,result});
        }
        return result;
    }
};
}
