#include "reader.h"
#include <algorithm>
#include <charconv>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <unistd.h>

// Android index-only survey tool. Optional logical file sizes allow inspection
// of bounded HTTP Range copies on a phone without transferring full checkpoints.
namespace {
using namespace stella;
struct Entry {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> shape;
    uint64_t offset=0,bytes=0;
    int layer=-1;
};
struct Survey {
    std::set<std::string> keys;
    std::map<std::string,uint64_t> storage;
    std::map<int,uint64_t> common,routed;
    std::map<uint32_t,uint64_t> byType;
    int count=0,declared=0,experts=0,active=0;
    int64_t logical=0;
    std::string architecture;
    void read(const char *path,uint64_t length,int index) {
        int fd=open(path,O_RDONLY|O_CLOEXEC);
        check(fd>=0,"Could not open index");
        Mapped file(fd);close(fd);
        Reader r(file);
        if(length==0) length=file.size;
        check(length>=file.size && length<=(1ull<<40),"invalid logical file size");
        logical+=length;
        check(r.num<uint32_t>()==0x46554747,"GGUF expected");
        auto ver=r.num<uint32_t>();check(ver==3||ver==2,"invalid GGUF version");
        auto nt=r.num<uint64_t>(),nk=r.num<uint64_t>();
        check(nt<=65536 && nk<=16384,"index too large");
        std::map<std::string,double> v;
        std::cout<<"SHARD "<<index<<" bytes="<<length<<" present="<<file.size<<" tensors="<<nt<<" keys="<<nk<<"\n";
        for(size_t i=0;i<nk;i++) {
            auto key=r.str(512);
            auto t=r.num<uint32_t>();
            if(t==8) {
                auto x=r.str();
                if(key=="general.architecture") architecture=x;
                if(key=="general.name" || key=="general.architecture" || key=="tokenizer.ggml.pre" ||
                   key=="tokenizer.ggml.model") std::cout<<"KEY "<<key<<" "<<x.substr(0,120)<<"\n";
            } else if(t==9) {
                auto type=r.num<uint32_t>();auto n=r.num<uint64_t>();
                check(n<=16777216,"array too large");
                std::cout<<"ARRAY "<<key<<" "<<type<<" "<<n<<"\n";
                r.skipArray(type,n);
            } else {
                v[key]=r.scalar(t);
                std::cout<<"VALUE "<<key<<" "<<v[key]<<"\n";
            }
        }
        check(v["split.no"]==index,"wrong shard number");
        if(v.count("split.count")) {
            check(v["split.count"]>=1 && v["split.count"]<=512,"bad shard count");
            if(!count) count=int(v["split.count"]);
            check(count==v["split.count"],"mixed shards");
        }
        if(v.count("split.tensors.count")) {
            check(v["split.tensors.count"]>0 && v["split.tensors.count"]<=1048576,"bad total tensor count");
            if(!declared) declared=int(v["split.tensors.count"]);
            check(declared==v["split.tensors.count"],"mixed tensor counts");
        }
        auto p=architecture+".";
        if(v.count(p+"expert_count")) experts=int(v[p+"expert_count"]);
        if(v.count(p+"expert_used_count")) active=int(v[p+"expert_used_count"]);
        std::vector<Entry> entries(nt);
        for(auto &e:entries) {
            e.name=r.str(256);
            check(keys.insert(e.name).second,"duplicate tensor");
            auto d=r.num<uint32_t>();
            check(d>=1 && d<=4,"unsupported rank");
            for(uint32_t j=0;j<d;j++) {
                uint64_t n=r.num<uint64_t>();check(n && n<=0x7fffffff,"bad dimension");e.shape.push_back(n);
            }
            e.type=r.num<uint32_t>();e.offset=r.num<uint64_t>();
            check(e.offset<length,"out of bounds");
            if(e.name.starts_with("blk.")) std::from_chars(e.name.data()+4,e.name.data()+e.name.size(),e.layer);
        }
        uint64_t a=v.count("general.alignment")?uint64_t(v["general.alignment"]):32;
        check(a>=8 && a<=65536 && !(a&(a-1)),"alignment error");
        const uint64_t base=(r.offset(file)+a-1)/a*a;
        std::cout<<"INDEX "<<r.offset(file)<<" BASE "<<base<<"\n";
        std::sort(entries.begin(),entries.end(),[](const Entry &a,const Entry &b){return a.offset<b.offset;});
        for(size_t i=0;i<entries.size();i++) {
            auto &e=entries[i];
            uint64_t end=i+1<entries.size()?base+entries[i+1].offset:length;
            check(base+e.offset<end && end<=length && e.offset%a==0,"invalid span");
            e.bytes=end-(base+e.offset);
            std::cout<<"T "<<index<<" "<<e.name<<" "<<e.type<<" "<<base+e.offset<<" "<<e.bytes<<" ";
            for(auto n:e.shape) std::cout<<n<<"x";
            std::cout<<"\n";
            byType[e.type]+=e.bytes;
            std::string group;
            if(e.name.find("_exps.")!=std::string::npos) {
                check(e.shape.size()==3 && e.shape.back()==uint64_t(experts),"unexpected expert rank");
                group="experts";
                routed[e.layer]+=e.bytes;
            } else if(e.name=="per_layer_token_embd.weight" ||
                    (e.name.find("engram")!=std::string::npos && e.bytes>=(1ull<<30))) group="engram_table";
            else if(e.name=="token_embd.weight") group="token_embedding";
            else if(e.name=="output.weight") group="output";
            else {
                group="remaining";
                if(e.layer>=0) common[e.layer]+=e.bytes;
            }
            storage[group]+=e.bytes;
        }
    }
    void report(int shards) {
        check(!count || count==shards,"incomplete set");
        check(!declared || keys.size()==size_t(declared),"tensor count mismatch");
        std::cout<<"TOTAL "<<architecture<<" files="<<shards<<" layers="<<common.size()<<" count="<<keys.size()
                 <<" bytes="<<logical<<" routed="<<experts<<" top="<<active<<"\n";
        for(auto &[type,n]:byType) std::cout<<"TYPE "<<type<<" "<<n<<"\n";
        for(auto &[group,n]:storage) std::cout<<"GROUP "<<group<<" "<<n<<"\n";
        uint64_t peak=0,requested=0;
        for(auto &[id,n]:common) {
            uint64_t read=experts?routed[id]/experts*active:0;
            peak=std::max(peak,read+n);requested+=read;
            std::cout<<"LAYER "<<id<<" fixed="<<n<<" selected="<<read<<"\n";
        }
        std::cout<<"PLAN max_layer_bytes="<<peak<<" all_selected_bytes="<<requested
                 <<" shared_plus_output_bytes="<<(storage["remaining"]+storage["output"])<<"\n";
    }
};
}
int main(int argc,char **argv) {
    try {
        check(argc>=3 && (argc%2)==1,"usage: stella-survey file1 bytes1 [file2 bytes2 ...] (0 uses file length)");
        Survey s;
        for(int i=1;i<argc;i+=2) s.read(argv[i],std::stoull(argv[i+1]),(i-1)/2);
        s.report((argc-1)/2);
    } catch(const std::exception &e) {std::cerr<<"Error: "<<e.what()<<"\n";return 1;}
}
