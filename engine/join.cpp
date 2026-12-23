// Android-only, byte-preserving split GGUF -> single GGUF converter.
// Sources are opened read-only. No merge operation removes or modifies an input.
#include "reader.h"
#include "deep_layout.h"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <set>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace {
using namespace stella;
using namespace stella::deep;
using Buffer=std::vector<byte>;
constexpr size_t Chunk=4ull<<20;
uint64_t align32(uint64_t n) {return (n+31)&~uint64_t(31);}
struct Descriptor {
    int fd;
    Descriptor(const std::string &name,int flags) {
        fd=open(name.c_str(),flags|O_CLOEXEC|O_NOFOLLOW,0600);
        if(fd<0) throw std::runtime_error("open "+name+" "+strerror(errno));
    }
    Descriptor(const Descriptor &)=delete;
    ~Descriptor() {close(fd);}
    uint64_t size() const {
        struct stat st{};
        check(fstat(fd,&st)==0 && S_ISREG(st.st_mode) && st.st_size>=0,"not a regular file");
        return st.st_size;
    }
    void io(bool writing,uint64_t off,size_t n,byte *ptr) const {
        while(n) {
            ssize_t done=writing?pwrite(fd,ptr,n,off):pread(fd,ptr,n,off);
            if(done<0 && errno==EINTR) continue;
            if(done<=0) throw std::runtime_error(std::string(writing?"write":"read")+" at "+
                              std::to_string(off)+(done<0?" "+std::string(strerror(errno)):" unexpected EOF"));
            ptr+=done;off+=done;n-=done;
        }
    }
    void sync() { check(fsync(fd)==0,"failed to flush output"); }
};
struct Segment {
    std::unique_ptr<Mapped> file;
    uint64_t inputOffset=0,bytes=0;
};
struct Plan {
    std::array<Segment,5> sources;
    Buffer header;
    std::set<std::string> names;
    uint64_t meta=0,payload=0;
    template<class T> void append(T v) {
        auto p=reinterpret_cast<const byte*>(&v);
        header.insert(header.end(),p,p+sizeof(T));
    }
    void index(const std::string &path,int id,bool planOnly) {
        auto &s=sources[id];
        Descriptor in(path,O_RDONLY);
        s.file=std::make_unique<Mapped>(in.fd,8<<20);
        auto &f=*s.file;
        check(f.size==Sizes[id] || (planOnly && f.size<Sizes[id]),"wrong shard size");
        Reader r(f);
        check(r.num<uint32_t>()==0x46554747 && r.num<uint32_t>()==3,"GGUF v3 required");
        auto count=r.num<uint64_t>(),keys=r.num<uint64_t>();
        check(count==uint64_t(Counts[id]) && keys<=2048,"bad shard order or tensor count");
        std::unordered_map<std::string,double> scalars;
        std::set<std::string> seen;
        for(uint64_t k=0;k<keys;k++) {
            size_t begin=r.offset(f);
            auto key=r.str(512);
            check(seen.insert(key).second,"duplicate GGUF metadata");
            auto t=r.num<uint32_t>();
            if(t==8) {
                auto v=r.str();
                if(key=="general.architecture") check(v=="deepseek41","wrong architecture");
                if(key=="general.name") check(v=="DeepSeek-V4.1-Flash-1214","wrong checkpoint");
            } else if(t==9) {
                auto kind=r.num<uint32_t>();auto n=r.num<uint64_t>();
                check(n<=1048576,"oversized GGUF array");
                r.skipArray(kind,n);
            } else scalars[key]=r.scalar(t);
            if(!key.starts_with("split.")) {
                if(id==0) {
                    header.insert(header.end(),f.base+begin,f.base+r.offset(f));
                    meta++;
                } else printf("auxiliary shard=%d key=%s\n",id+1,key.c_str());
            }
        }
        check(seen.contains("split.no") && scalars["split.no"]==id &&
              scalars["split.count"]==5 && scalars["split.tensors.count"]==TensorCount,"incorrect shard metadata");
        if(!id) check(meta==93 && seen.contains("general.architecture") && seen.contains("general.name") &&
                      scalars["deepseek41.block_count"]==40 && seen.contains("tokenizer.ggml.tokens"),
                      "wrong first shard metadata");
        check(!scalars.count("general.alignment") || scalars["general.alignment"]==32,"unexpected alignment");
        uint64_t next=0;
        for(size_t k=0;k<count;k++) {
            size_t begin=r.offset(f);
            auto name=r.str(256);
            check(names.insert(name).second,"duplicate tensor "+name);
            auto rank=r.num<uint32_t>();
            check(rank>=1 && rank<=3,"bad tensor rank");
            int d[]={1,1,1};
            for(uint32_t j=0;j<rank;j++) {
                auto n=r.num<uint64_t>();check(n>0 && n<=1000000000,"bad dimension");d[j]=int(n);
            }
            auto type=r.num<uint32_t>();
            auto stride=rowBytes(type,d[0]);
            check(stride<=Sizes[id]/d[1]/d[2],"impossible tensor length");
            auto end=r.offset(f);
            auto offset=r.num<uint64_t>();
            check(offset==next,"unexpected tensor order or alignment");
            header.insert(header.end(),f.base+begin,f.base+end);
            append<uint64_t>(payload+offset);
            next+=align32(stride*d[1]*d[2]);
            check(next<=Sizes[id],"payload overflow");
        }
        s.inputOffset=count?align32(r.offset(f)):r.offset(f);
        s.bytes=next;
        check(s.inputOffset+next==Sizes[id],"incomplete tensor data");
        printf("source=%d skip=%llu payload=%llu merged_offset=%llu\n",id+1,
            (unsigned long long)s.inputOffset,(unsigned long long)next,(unsigned long long)payload);
        payload+=next;
    }
    Plan(char **args,bool planOnly) {
        append<uint32_t>(0x46554747);
        append<uint32_t>(3);
        append<uint64_t>(TensorCount);
        append<uint64_t>(0);
        for(int i=0;i<5;i++) index(args[i],i,planOnly);
        check(payload==DataBytes && names.size()==TensorCount,"invalid merged data size");
        memcpy(header.data()+16,&meta,sizeof(meta));
        header.resize(align32(header.size()),0);
        printf("GGUF v3 tensors=%zu metadata=%llu header=%zu payload=%llu total=%llu\n",
               names.size(),(unsigned long long)meta,header.size(),(unsigned long long)payload,
               (unsigned long long)(header.size()+payload));
    }
    void writeHeader(Descriptor &out,bool verify) {
        auto n=out.size();
        check(n==0 || n>=header.size(),"partial header, refusing to replace");
        if(verify || n) {
            Buffer copy(header.size());
            out.io(false,0,copy.size(),copy.data());
            check(copy==header,"merged header mismatch, refusing to replace");
        } else {
            out.io(true,0,header.size(),header.data());
            out.sync();
        }
    }
    void transfer(Descriptor &out,bool verify) {
        uint64_t total=header.size()+payload,existing=out.size();
        check(verify?existing==total:existing<=total,"unexpected output size");
        if(!verify) {
            struct statvfs stat{};
            check(fstatvfs(out.fd,&stat)==0 && uint64_t(stat.f_bavail)*stat.f_frsize>
                  total-existing+(4ull<<30),"not enough free storage for the complete merge");
        }
        writeHeader(out,verify);
        Buffer src(Chunk),dst(Chunk);
        uint64_t offset=header.size(),last=offset;
        auto start=std::chrono::steady_clock::now();
        for(auto &s:sources) {
            for(uint64_t from=0;from<s.bytes;) {
                auto n=std::min<uint64_t>(s.bytes-from,Chunk);
                bool compare=verify || offset<existing;
                if(compare) n=std::min(n,existing-offset);
                s.file->readAt(s.inputOffset+from,n,src.data());
                if(compare) {
                    out.io(false,offset,n,dst.data());
                    check(!memcmp(src.data(),dst.data(),n),"payload mismatch at "+std::to_string(offset));
                } else {
                    out.io(true,offset,n,src.data());
                }
                offset+=n;from+=n;
                if(offset-last>=(1ull<<30) || offset==total) {
                    double t=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                    printf("%s %llu/%llu %.2f%% %.1f MB/s\n",compare?"compare":"merge",
                           (unsigned long long)offset,(unsigned long long)total,
                           100.*offset/total,(offset-header.size())/1e6/t);
                    last=offset;
                }
            }
            if(!verify) out.sync();
        }
        check(offset==total && out.size()==total,"bad final length");
        if(verify) puts("PASS merged metadata, 1043 tensor offsets and all payload bytes");
    }
};
}
int main(int argc,char **argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    try {
        check(argc==8,"usage: stella-join plan|merge|verify output source1 ... source5");
        std::string mode=argv[1],target=argv[2];
        bool planOnly=mode=="plan",verify=mode=="verify";
        check(planOnly || verify || mode=="merge","invalid operation");
        Plan plan(argv+3,planOnly);
        if(planOnly && target=="-") return 0;
        if(!verify) check(target.ends_with(planOnly?".header":".stellalink-merge"),"unexpected target suffix");
        // Shared storage on some Android builds rejects flock. Serialize all
        // copies of this ADB utility before opening a writer, using a stable
        // shell-owned inode on /data. Process death releases the kernel lock.
        Descriptor guard("/data/local/tmp/stellalink-join-"+std::to_string(geteuid())+".lock",
                         O_RDWR|O_CREAT|O_NONBLOCK);
        struct stat lockStat{};
        check(fstat(guard.fd,&lockStat)==0 && S_ISREG(lockStat.st_mode) &&
              lockStat.st_uid==geteuid() && lockStat.st_nlink==1,"unexpected writer lock file");
        if(flock(guard.fd,(verify?LOCK_SH:LOCK_EX)|LOCK_NB)!=0)
            throw std::runtime_error(std::string("another merge or a lock error: ")+strerror(errno));
        Descriptor out(target,verify?O_RDONLY:(O_CREAT|O_RDWR));
        if(!verify && flock(out.fd,LOCK_EX|LOCK_NB)!=0) {
            const int err=errno;
            if(err==EWOULDBLOCK || err==EAGAIN || err==EINTR)
                throw std::runtime_error("temporary output in use");
            printf("shared storage flock: %s, using exclusive Android tool lock\n",strerror(err));
        }
        if(planOnly) {
            plan.writeHeader(out,false);
            check(out.size()==plan.header.size(),"unexpected plan size");
            return 0;
        }
        if(!verify) plan.transfer(out,false);
        plan.transfer(out,true);
        return 0;
    } catch(const std::exception &e) {fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
