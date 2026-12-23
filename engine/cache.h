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
    std::vector<byte> storage;
    Tensor gate,up,down;
    Expert(const ExpertSource &layer,int id) :storage(layer.bytes()) {
        byte *dst=storage.data();
        auto copy=[&](const ExpertSource::Matrix &m) {
            auto t=m.tensor;
            check(id>=0 && id<t.planes,"专家索引越界");
            size_t bytes=t.planeBytes();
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
    explicit ExpertCache(const Weights &w,int cacheMiB) {
        auto matrix=[&](const Tensor &t) {
            return ExpertSource::Matrix{&w.file,t,size_t(t.data-w.file.base)};
        };
        if(w.experts) for(auto &l:w.blocks)
            sources.push_back({matrix(l.gate),matrix(l.up),matrix(l.down)});
        start(cacheMiB);
    }
    ExpertCache(std::vector<ExpertSource> weights,int cacheMiB):sources(std::move(weights)) {
        start(cacheMiB);
    }
private:
    void start(int cacheMiB) {
        if(sources.empty()) return;
        size_t perLayer=(size_t(cacheMiB)<<20)/sources.size();
        for(auto &l:sources) banks.push_back({std::min<size_t>(l.gate.tensor.planes,perLayer/l.bytes()),{},
                                             std::vector<uint8_t>(l.gate.tensor.planes)});
        try {for(int i=0;i<3;i++) loaders.emplace_back([this]{worker();});}
        catch (...) {shutdown();throw;}
    }
public:
    ~ExpertCache(){shutdown();}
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
