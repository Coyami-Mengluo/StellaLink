#pragma once
#include "cuda_driver.h"
#include "cache.h"
#include <algorithm>
#include <chrono>
#include <deque>

namespace stella::cuda {
// All matrix products stay on CUDA. Download only the router's top-k ids.
// A hot slot belongs to one layer. The scratch arena is reused by every
// layer, after the preceding layer's kernels on the same stream.
class ExpertPager {
    struct Bank {
        Ptr base=0;
        std::vector<int> slots;
        std::vector<int> at;
        std::vector<int> heat;
        unsigned ticks=0;
    };
    std::vector<Bank> banks;
    Ptr scratch=0,table=0;
    std::vector<int> selected,counts,miss;
    std::vector<Ptr> planes,pointers;
    WeightStream *stream=nullptr;
    size_t scratchBytes=0;
    int slotCount=0,extraSlots=0;

    void checkpoint() const {
        if(stream->cancel.load(std::memory_order_relaxed)) throw Cancelled{};
    }
    // Do not evict an expert still referenced by any row in this batch.
    int choose(const Bank &bank,int id) const {
        int victim=-1,score=bank.heat[id];
        for(int i=0;i<int(bank.slots.size());i++) {
            int old=bank.slots[i];
            if(old<0) return i;
            if(!counts[old] && bank.heat[old]<score) {
                score=bank.heat[old];
                victim=i;
            }
        }
        return victim;
    }
    static void upload(Gpu &gpu,Ptr dest,const Expert &part) {
        auto packed=[](const Tensor &t){return t.type==Q8_0 && t.cols%128==0;};
        if(!packed(part.gate) && !packed(part.up) && !packed(part.down))
            gpu.uploadPlane(dest,part.storage.data(),part.storage.size());
        else for(auto t:{&part.gate,&part.up,&part.down}) {
            gpu.place(dest,*t);
            dest+=t->planeBytes();
        }
    }
public:
    explicit operator bool() const {return stream!=nullptr;}
    std::string slots() const {
        return std::to_string(slotCount)+(extraSlots?"–"+std::to_string(slotCount+1):"");
    }
    void init(Gpu &gpu,WeightStream &state,const Weights &w,int first,int end,int batch) {
        stream=&state;
        size_t rowBytes=0,largest=0;
        for(int i=first;i<end;i++) {
            size_t size=w.blocks[i].expertBytes();
            largest=std::max(largest,size);
            rowBytes+=size;
        }
        const int jobs=batch*w.used;
        gpu.initUploads(largest);
        table=gpu.reserve(3ull*jobs*sizeof(Ptr));
        // Missing ids can all be distinct. A scratch slot is only needed
        // if the expert is not resident in this layer's hot bank.
        const size_t remaining=gpu.limit-gpu.used;
        auto staging=[&](int hot){return largest*std::min(jobs,w.experts-hot);};
        check(rowBytes && remaining>=staging(0),"CUDA 显存不足以调入当前批次的专家");
        slotCount=int(std::min<size_t>(w.experts,remaining/rowBytes));
        while(slotCount>0 && slotCount*rowBytes+staging(slotCount)>remaining) --slotCount;
        scratchBytes=staging(slotCount);
        if(scratchBytes) scratch=gpu.reserve(scratchBytes);
        state.capacity=slotCount*rowBytes;
        state.resident=0;
        auto spare=remaining-state.capacity-scratchBytes;
        banks.resize(end);
        for(int i=first;i<end;i++) {
            auto &b=banks[i];
            const auto bytes=w.blocks[i].expertBytes();
            int slots=slotCount;
            // A remainder smaller than one expert per layer can still
            // hold individual planes. Never charge the staging area twice.
            if(slots<w.experts && spare>=bytes) {
                slots++;extraSlots++;
                state.capacity+=bytes;
                spare-=bytes;
            }
            if(slots) b.base=gpu.reserve(bytes*slots);
            b.slots.assign(slots,-1);
            b.at.assign(w.experts,-1);
            b.heat.resize(w.experts);
        }
        counts.resize(w.experts);
        planes.resize(w.experts);
        selected.resize(jobs);
        pointers.resize(3ull*jobs);
        miss.reserve(w.experts);
    }
    Ptr bind(Gpu &gpu,int layer,const Layer &l,Ptr ids,int jobs) {
        checkpoint();
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        auto elapsed=[&] {return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        const size_t size=l.expertBytes();
        auto &b=banks[layer];
        auto &cache=stream->cache;
        auto &stats=stream->stats;
        gpu.copy(selected.data(),ids,sizeof(int)*jobs);
        // Includes waiting on the previous FFN, this layer's attention
        // and routing. These are wall times, not CUDA kernel timestamps.
        stats.routeWaitMs+=elapsed();
        std::fill(counts.begin(),counts.end(),0);
        if((++b.ticks%16)==0) for(auto &heat:b.heat) heat/=2;
        miss.clear();
        for(int i=0;i<jobs;i++) {
            int id=selected[i];
            check(id>=0 && id<l.gate.planes,"CUDA 返回了无效的专家编号");
            b.heat[id]++;
            if(counts[id]++) continue;
            stats.gpuExpertCalls++;
            if(int slot=b.at[id];slot>=0) {
                stats.gpuExpertHits++;
                planes[id]=b.base+slot*size;
            } else miss.push_back(id);
        }
        cache.prepare(layer,miss);
        // The host cache and the GPU cache are disjoint. Limit outstanding
        // reads even when prefill selects all experts in a layer.
        std::deque<ExpertCache::Ticket> tickets;
        size_t next=0,used=0;
        for(int id:miss) {
            if(stream->cancel.load(std::memory_order_relaxed)) {
                for(auto &ticket:tickets) if(ticket.pending.valid()) ticket.pending.wait();
                throw Cancelled{};
            }
            while(next<miss.size() && tickets.size()<5)
                tickets.emplace_back(cache.request(layer,miss[next++],stats));
            int slot=choose(b,id);
            start=Clock::now();
            auto part=slot<0?cache.get(layer,tickets.front()):cache.promote(layer,tickets.front());
            stats.expertReadMs+=elapsed();
            tickets.pop_front();
            Ptr dest;
            if(slot>=0) {
                dest=b.base+slot*size;
                int old=b.slots[slot];
                if(old>=0) {
                    b.at[old]=-1;
                    b.slots[slot]=-1;
                    stream->resident-=size;
                }
            } else {
                check(used+size<=scratchBytes,"CUDA 专家工作区越界");
                dest=scratch+used;
                used+=size;
            }
            start=Clock::now();
            upload(gpu,dest,*part);
            stats.expertCopyMs+=elapsed();
            stats.expertUploadBytes+=size;
            if(slot>=0) {
                b.at[id]=slot;
                b.slots[slot]=id;
                stream->resident+=size;
            }
            planes[id]=dest;
        }
        for(int i=0;i<jobs;i++) {
            Ptr p=planes[selected[i]];
            pointers[i]=p;
            pointers[jobs+i]=p+l.gate.planeBytes();
            pointers[2*jobs+i]=p+l.gate.planeBytes()+l.up.planeBytes();
        }
        start=Clock::now();
        gpu.upload(table,pointers.data(),3ull*jobs*sizeof(Ptr));
        stats.expertCopyMs+=elapsed();
        return table;
    }
};
} // namespace stella::cuda
