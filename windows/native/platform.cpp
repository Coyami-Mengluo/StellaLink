#include "engine.h"
#include "dense.h"
#include "windows_kv.h"
#include <algorithm>
#include <cstring>
#include <io.h>
#include <stdexcept>
#include <windows.h>
#include <objbase.h>
#include <winioctl.h>

namespace stella {
Mapped::Mapped(int source,size_t maximumMapping) {
    static_assert(sizeof(size_t)==8);
    const auto handle=reinterpret_cast<HANDLE>(_get_osfhandle(source));
    LARGE_INTEGER amount{};
    check(GetFileType(handle)==FILE_TYPE_DISK && GetFileSizeEx(handle,&amount) &&
          amount.QuadPart>=32 && amount.QuadPart<=(1ll<<40),"请选择完整的本地 GGUF 文件");
    size=size_t(amount.QuadPart);
    mappedSize=std::min(size,maximumMapping);
    HANDLE mapping=CreateFileMappingW(handle,nullptr,PAGE_READONLY,0,0,nullptr);
    check(mapping!=nullptr,"无法创建模型映射，请检查磁盘和文件访问权限");
    auto data=MapViewOfFile(mapping,FILE_MAP_READ,0,0,mappedSize);
    CloseHandle(mapping);
    check(data!=nullptr,"无法映射 GGUF 文件");
    fd=_dup(source);
    if(fd<0) {
        UnmapViewOfFile(data);
        throw std::runtime_error("无法保留模型句柄");
    }
    base=static_cast<const byte*>(data);
}
Mapped::~Mapped() {
    if(direct) CloseHandle(direct);
    if(fd>=0) {
        if(base) UnmapViewOfFile(base);
        _close(fd);
    }
}
void Mapped::read(const byte *address,size_t length,byte *to) const {
    readAt(address-base,length,to);
}
void Mapped::enableDirect() {
    if(fd<0 || direct) return;
    // Keep the original immutable mapping for metadata, CPU shared
    // matrices and GPU uploads. Avoid polluting the OS file cache with
    // multi-GiB random reads from uncached experts.
    auto h=ReOpenFile(reinterpret_cast<HANDLE>(_get_osfhandle(fd)),GENERIC_READ,FILE_SHARE_READ,
                      FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED|FILE_FLAG_RANDOM_ACCESS);
    if(h!=INVALID_HANDLE_VALUE) direct=h;
}
namespace {
struct ReadWindow {
    static constexpr size_t slot=2ull<<20,align=4096;
    HANDLE event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
    byte *buffer=static_cast<byte*>(VirtualAlloc(nullptr,slot,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE));
    ~ReadWindow() {
        if(event) CloseHandle(event);
        if(buffer) VirtualFree(buffer,0,MEM_RELEASE);
    }
    OVERLAPPED range{};
    DWORD actual=0;
    bool pending=false;
    bool start(HANDLE handle,uint64_t offset,size_t count) {
        if(!event || !buffer || offset%align+count>slot) return false;
        uint64_t base=offset-offset%align;
        DWORD bytes=DWORD((count+offset%align+align-1)&~(align-1));
        range={};
        range.Offset=DWORD(base);
        range.OffsetHigh=DWORD(base>>32);
        range.hEvent=event;
        pending=!ReadFile(handle,buffer,bytes,&actual,&range);
        return !pending || GetLastError()==ERROR_IO_PENDING;
    }
    bool finish(HANDLE handle,uint64_t offset,size_t count,byte *out) {
        if(pending && !GetOverlappedResult(handle,&range,&actual,TRUE)) return false;
        if(actual<count+offset%align) return false;
        std::memcpy(out,buffer+offset%align,count);
        return true;
    }
    bool read(HANDLE handle,uint64_t offset,size_t count,byte* out) {
        while(count) {
            auto n=std::min<size_t>(slot-offset%align,count);
            if(!start(handle,offset,n) || !finish(handle,offset,n,out)) return false;
            out+=n;count-=n;offset+=n;
        }
        return true;
    }
};
}
bool Mapped::readExpert(const uint64_t *offsets,const size_t *sizes,byte *out) const {
    // Gate, up and down are separated in the GGUF. Submit independent
    // reads before waiting, also for a decode step with only one miss.
    if(!direct) return false;
    for(int i=0;i<3;i++) {
        check(offsets[i]<=mappedSize && sizes[i]<=mappedSize-offsets[i],"专家权重范围无效");
        if(sizes[i]<(64ull<<10) || sizes[i]>ReadWindow::slot-offsets[i]%ReadWindow::align)
            return false;
    }
    thread_local ReadWindow planes[3];
    int started=0;
    for(;started<3;started++)
        if(!planes[started].start(direct,offsets[started],sizes[started])) break;
    bool success=started==3;
    // Drain every request even if a different plane failed.
    for(int i=0;i<started;i++) {
        if(!planes[i].finish(direct,offsets[i],sizes[i],out)) success=false;
        out+=sizes[i];
    }
    if(success) directBytes.fetch_add(sizes[0]+sizes[1]+sizes[2],std::memory_order_relaxed);
    return success;
}
void Mapped::readAt(uint64_t offset,size_t length,byte *to) const {
    check(offset<=mappedSize && length<=mappedSize-offset,"权重范围无效");
    if(direct && length>=(64ull<<10)) {
        // Exclusive event and aligned buffer per loader. No shared file
        // pointer. Volumes without direct I/O retain the mapping path.
        thread_local ReadWindow window;
        if(window.read(direct,offset,length,to)) {
            directBytes.fetch_add(length,std::memory_order_relaxed);
            return;
        }
    }
    std::memcpy(to,base+offset,length);
}
// Windows owns eviction of read-only mapped file pages.
void Mapped::discard(const byte*,size_t) const {}
void Mapped::dropPages(const byte*,size_t) const {}

KvStore::~KvStore() {
    if(ram) VirtualFree(ram,0,MEM_RELEASE);
    if(file) CloseHandle(file);
}
void KvStore::init(size_t bytes,int scratch) {
    check(!length && bytes>0 && bytes<=(1ull<<42),"KV 缓存大小异常");
    partition(bytes,scratch<0?bytes:0,0);
}
void KvStore::pilot(size_t bytes) {
    check(!length && bytes>0 && bytes<=(1ull<<42),"KV 校验范围无效");
    // GPU verification reads only a few rows per plane, even for a huge
    // context. Reserve address space and commit only pages that are written.
    ram=static_cast<byte*>(VirtualAlloc(nullptr,bytes,MEM_RESERVE,PAGE_READWRITE));
    check(ram!=nullptr,"无法为 KV 校验保留地址空间");
    length=bytes;
    lazyCommit=true;
}
void KvStore::partition(size_t bytes,size_t ramCapacity,size_t gpuPrefix) {
    check((!length || lazyCommit) && bytes && bytes<=(1ull<<42) && ramCapacity<=bytes && gpuPrefix<=bytes,
          "KV 分配范围无效");
    if(ram) {VirtualFree(ram,0,MEM_RELEASE);ram=nullptr;}
    length=bytes;
    lazyCommit=false;
    ramStart=length-ramCapacity;
    fileStart=std::min(gpuPrefix,ramStart);
    committedStart=std::max(gpuPrefix,ramStart);
    if(ramCapacity) {
        ram=static_cast<byte*>(VirtualAlloc(nullptr,ramCapacity,MEM_RESERVE,PAGE_READWRITE));
        check(ram!=nullptr,"无法保留 KV 地址空间");
        if(committedStart<length)
            check(VirtualAlloc(ram+(committedStart-ramStart),length-committedStart,MEM_COMMIT,PAGE_READWRITE),
                  "分配 KV 内存失败，请缩短上下文或切换到存储");
    }
    if(fileStart<ramStart) openFile(ramStart-fileStart);
}
void KvStore::migrate() {
    if(committedStart>ramStart) {
        check(VirtualAlloc(ram,committedStart-ramStart,MEM_COMMIT,PAGE_READWRITE),
              "显存回迁时 KV 内存不足，请启用自动存储");
        committedStart=ramStart;
    }
    if(ramStart && !file) openFile(ramStart);
}
void KvStore::openFile(size_t bytes) {
    wchar_t folder[MAX_PATH+1]{},name[48]{};
    DWORD n=GetTempPathW(MAX_PATH,folder);
    GUID unique{};
    check(n && n<MAX_PATH && SUCCEEDED(CoCreateGuid(&unique)) && StringFromGUID2(unique,name,48),
          "无法准备系统临时目录");
    ULARGE_INTEGER space{};
    check(GetDiskFreeSpaceExW(folder,&space,nullptr,nullptr) && space.QuadPart>=bytes+(512ull<<20),
          "临时目录所在磁盘可用空间不足");
    auto path=std::wstring(folder)+L"StellaLink-"+name+L".kv";
    HANDLE temp=CreateFileW(path.c_str(),GENERIC_READ|GENERIC_WRITE|DELETE,0,nullptr,CREATE_NEW,
        FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_RANDOM_ACCESS|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    check(temp!=INVALID_HANDLE_VALUE,"无法创建私有 KV 临时文件");
    file=temp;
    DWORD unused=0;
    DeviceIoControl(temp,FSCTL_SET_SPARSE,nullptr,0,nullptr,0,&unused,nullptr);
}
uint64_t KvStore::allocatedBytes() const {
    FILE_STANDARD_INFO stat{};
    return file && GetFileInformationByHandleEx(file,FileStandardInfo,&stat,sizeof(stat))?
        uint64_t(stat.AllocationSize.QuadPart):0;
}
void KvStore::reset() {
    if(file) {
        LARGE_INTEGER zero{};
        check(SetFilePointerEx(file,zero,nullptr,FILE_BEGIN) && SetEndOfFile(file),"无法回收 KV 临时空间");
    }
    // Unreferenced memory is never read as history. Release committed pages on
    // reset and restore valid zeroed storage before the next generation.
    if(ram && committedStart<length) {
        auto address=ram+(committedStart-ramStart);
        if(VirtualFree(address,length-committedStart,MEM_DECOMMIT) && !lazyCommit) {
            if(!VirtualAlloc(address,length-committedStart,MEM_COMMIT,PAGE_READWRITE)) {
                VirtualFree(ram,0,MEM_RELEASE);ram=nullptr;
                throw std::runtime_error("无法重新分配 KV 内存，请重新加载模型");
            }
        }
    }
}
void KvStore::transfer(size_t offset,void *data,size_t count,bool write) const {
    bounds(offset,count);
    if(!count) return;
    if(offset>=ramStart) {
        check(ram && offset>=committedStart,"KV 内存区域尚未启用");
        auto address=ram+(offset-ramStart);
        if(write) {
            if(lazyCommit) check(VirtualAlloc(address,count,MEM_COMMIT,PAGE_READWRITE),"KV 校验内存不足");
            std::memcpy(address,data,count);
        } else std::memcpy(data,address,count);
        return;
    }
    check(file!=nullptr,"KV 存储已释放");
    // Put the original CPU interval at the start of the file. If a GPU
    // prefix migrates later, append it without invalidating CPU KV.
    check(count<=(offset<fileStart?fileStart:ramStart)-offset,"KV 请求跨越分配边界");
    offset=offset<fileStart?ramStart-fileStart+offset:offset-fileStart;
    auto cursor=static_cast<byte*>(data);
    while(count) {
        OVERLAPPED range{};
        range.Offset=DWORD(offset);
        range.OffsetHigh=DWORD(offset>>32);
        DWORD actual=0,n=DWORD(std::min(count,size_t(1u<<22)));
        BOOL ok=write?WriteFile(file,cursor,n,&actual,&range):ReadFile(file,cursor,n,&actual,&range);
        check(ok && actual>0 && actual<=n,"KV 临时文件读写失败，请检查磁盘空间");
        cursor+=actual;offset+=actual;count-=actual;
    }
}

void HostWeights::stage(Weights &w,int first,int end,bool head,uint64_t budget) {
    auto stageGroup=[&](auto visit) {
        size_t size=0;
        auto stride=[](const Tensor &t){return (t.bytes()+15)&~size_t(15);};
        visit([&](const Tensor &t){size+=stride(t);});
        if(!size || size>budget-allocated) return;
        auto buffer=std::unique_ptr<byte[]>(new(std::nothrow) byte[size]);
        if(!buffer) return; // Keep using the mapping if RAM has shrunk.
        blocks.push_back(std::move(buffer));
        byte *dest=blocks.back().get();
        visit([&](const Tensor &t) {
            std::memcpy(dest,t.data,t.bytes());
            // All source objects here belong to this mutable Weights.
            const_cast<Tensor&>(t).data=dest;
            dest+=stride(t);
            bytes+=t.bytes();
        });
        allocated+=size;
    };
    if(head) {
        bool tied=w.output.data==w.embed.data;
        stageGroup([&](auto use){use(w.output);use(w.norm);});
        if(tied) w.embed.data=w.output.data;
    }
    for(int i=first;i<end;i++) stageGroup([&](auto use){w.blocks[i].shared(use);});
}

// Android-only output projection. Desktop uses a contiguous GPU prefix.
uint64_t extraBudget(const Tensor&,Offload) {return 0;}
std::unique_ptr<Projection> Projection::make(const Tensor&,Offload,Math&) {
    throw std::runtime_error("Windows 当前使用 CPU");
}
} // namespace stella
