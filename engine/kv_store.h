#pragma once
#ifdef _WIN32
#include "windows_kv.h"
#else
#include "gguf.h"
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace stella {
// A session-private array with lazy anonymous pages or sparse positional I/O.
// Disk writes use pwrite, not a writable mapping: ENOSPC becomes a recoverable
// error instead of SIGBUS. Never accept a named file or the model as scratch.
class KvStore {
    int fd=-1;
    byte *ram=nullptr;
    size_t length=0;
    void bounds(size_t offset,size_t count) const {
        check(offset<=length && count<=length-offset,"KV 缓存越界");
    }
public:
    KvStore()=default;
    KvStore(const KvStore&)=delete;
    KvStore& operator=(const KvStore&)=delete;
    ~KvStore() {
        if(ram) munmap(ram,length);
        if(fd>=0) close(fd);
    }
    void init(size_t bytes,int scratch) {
        check(!length && bytes>0 && bytes<=(1ull<<42),"KV 缓存大小异常");
        length=bytes;
        if(scratch>=0) {
            struct stat st{};
            struct statvfs fs{};
            check(fstat(scratch,&st)==0 && S_ISREG(st.st_mode) && st.st_size==0 &&
                  st.st_nlink==0 && st.st_uid==getuid() && (fcntl(scratch,F_GETFL)&O_ACCMODE)==O_RDWR,
                  "KV 缓存需要独立的匿名临时文件");
            check(fstatvfs(scratch,&fs)==0 && uint64_t(fs.f_bavail)*fs.f_frsize>=bytes+(512ull<<20),
                  "可用存储空间不足，请缩短上下文");
            fd=fcntl(scratch,F_DUPFD_CLOEXEC,0);
            check(fd>=0,"无法保留 KV 临时文件");
        } else {
            void *p=mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
            check(p!=MAP_FAILED,"无法分配 KV 缓存，可改用存储模式");
            ram=static_cast<byte*>(p);
        }
    }
    bool disk() const {return fd>=0;}
    uint64_t allocatedBytes() const {
        struct stat st{};
        return disk() && fstat(fd,&st)==0 ? uint64_t(st.st_blocks)*512 : 0;
    }
    void reset() {
        if(ram) madvise(ram,length,MADV_DONTNEED);
        if(fd>=0) check(ftruncate(fd,0)==0,"无法回收 KV 临时空间");
    }
    void put(size_t offset,const void *data,size_t count) {
        bounds(offset,count);
        if(ram) {std::memcpy(ram+offset,data,count);return;}
        auto ptr=static_cast<const byte*>(data);
        while(count) {
            ssize_t n=pwrite(fd,ptr,count,off_t(offset));
            if(n<0 && errno==EINTR) continue;
            check(n>0,"写入 KV 缓存失败，请检查剩余空间");
            count-=size_t(n);
            offset+=size_t(n);
            ptr+=n;
        }
    }
    void get(size_t offset,void *data,size_t count) const {
        bounds(offset,count);
        if(ram) {std::memcpy(data,ram+offset,count);return;}
        auto ptr=static_cast<byte*>(data);
        while(count) {
            ssize_t n=pread(fd,ptr,count,off_t(offset));
            if(n<0 && errno==EINTR) continue;
            check(n>0,"无法读取 KV 缓存，请重新加载模型");
            count-=size_t(n);
            offset+=size_t(n);
            ptr+=n;
        }
    }
    // For RAM-backed sessions query the original bytes without an extra copy.
    template<class T> const T *view(size_t offset,size_t n,std::vector<T> &tile) const {
        bounds(offset,n*sizeof(T));
        if(ram) return reinterpret_cast<const T*>(ram+offset);
        tile.resize(n);
        get(offset,tile.data(),n*sizeof(T));
        return tile.data();
    }
};
}
#endif
