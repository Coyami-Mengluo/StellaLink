#pragma once
#include "gguf.h"
namespace stella {
class KvStore {
    void *file=nullptr;
    byte *ram=nullptr;
    size_t length=0,ramStart=0,fileStart=0,committedStart=0;
    bool lazyCommit=false;
    void openFile(size_t bytes);
    void transfer(size_t offset,void *data,size_t count,bool write) const;
    void bounds(size_t offset,size_t count) const {
        check(offset<=length && count<=length-offset,"KV 缓存越界");
    }
public:
    KvStore()=default;
    KvStore(const KvStore&)=delete;
    KvStore &operator=(const KvStore&)=delete;
    ~KvStore();
    // Desktop uses an explicit mode flag, never a file descriptor supplied by a peer.
    void init(size_t bytes,int scratch);
    // CPU owns a contiguous suffix. Prefix storage remains uncommitted
    // unless GPU KV has to migrate back to the host.
    void pilot(size_t bytes);
    void partition(size_t bytes,size_t ramCapacity,size_t gpuPrefix);
    void migrate();
    size_t ramBytes() const {return length-ramStart;}
    bool disk() const {return file!=nullptr;}
    uint64_t allocatedBytes() const;
    void reset();
    void put(size_t offset,const void *data,size_t count) {
        transfer(offset,const_cast<void*>(data),count,true);
    }
    void get(size_t offset,void *data,size_t count) const {transfer(offset,data,count,false);}
    template<class T> const T *view(size_t offset,size_t n,std::vector<T> &tile) const {
        check(n<=length/sizeof(T),"KV 缓存越界");
        bounds(offset,n*sizeof(T));
        if(offset>=ramStart && ram) return reinterpret_cast<const T*>(ram+(offset-ramStart));
        tile.resize(n);
        get(offset,tile.data(),n*sizeof(T));
        return tile.data();
    }
};

// Cached layers own their bytes independently of the OS read-only file
// cache. Experts retain their own bounded LRU and are never copied here.
class HostWeights {
    std::vector<std::unique_ptr<byte[]>> blocks;
public:
    uint64_t bytes=0,allocated=0;
    void stage(Weights &w,int first,int end,bool head,uint64_t budget);
};
} // namespace stella
