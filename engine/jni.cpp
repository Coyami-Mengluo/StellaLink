#include "engine.h"
#include "llama_session.h"
#include <bit>
#include "q4_engine.h"
#include "deep.h"
#include "reader.h"
#include "deep_layout.h"
#include <sys/stat.h>
#include "device.h"
#include <jni.h>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

using namespace stella;
namespace {
std::mutex guard;
std::unordered_map<jlong,std::shared_ptr<Session>> sessions;
jlong nextId=1;
std::shared_ptr<Session> acquire(jlong id) {
    std::lock_guard lock(guard);
    auto it=sessions.find(id);
    check(it!=sessions.end(),"模型还未加载");
    return it->second;
}
jlong registerSession(std::shared_ptr<Session> engine) {
    std::lock_guard lock(guard);
    jlong id=nextId++;
    sessions.emplace(id,std::move(engine));
    return id;
}
bool q4Candidate(int fd) {
    Mapped header(fd,128ull<<20);return q4::candidate(header);
}
bool deepCandidate(int fd) {
    struct stat info{};
    return fstat(fd,&info)==0 && info.st_size>=0 && uint64_t(info.st_size)>=deep::DataBytes &&
           uint64_t(info.st_size)<=deep::DataBytes+(8ull<<20);
}
void failure(JNIEnv *env,const std::exception &e) {
    if(!env->ExceptionCheck()) {
        auto cls=env->FindClass("java/lang/IllegalStateException");
        if(cls) env->ThrowNew(cls,e.what());
    }
}
}
#define BRIDGE(ret,name) extern "C" JNIEXPORT ret JNICALL Java_io_stellalink_app_Native_##name

BRIDGE(jstring,devices)(JNIEnv *env,jobject) {
    try {return env->NewStringUTF(stella::devices().c_str());}
    catch(const std::exception &e){failure(env,e);return nullptr;}
}
namespace {
jlongArray inspection(JNIEnv *env,q4::Layout &&w) {
    if(!w.vocab.tokens.empty()) {Tokenizer verified(std::move(w.vocab));}
    const auto values=w.fields();
    const std::vector<jlong> fields(values.begin(),values.end());
    const auto count=static_cast<jsize>(fields.size());
    auto arr=env->NewLongArray(count);
    if(arr)env->SetLongArrayRegion(arr,0,count,fields.data());
    return arr;
}
jlongArray inspection(JNIEnv *env,Weights &&w) {
    // Validate the tokenizer at both entry points. Match open() without
    // constructing a KV cache or materializing model weights.
    auto chat=w.vocab.chat; auto split=w.vocab.split; bool bos=w.vocab.addBos;
    Tokenizer verified(std::move(w.vocab));
    jlong fields[]={jlong(w.file.size),jlong(w.always),w.context,jlong(w.kvBytes(1)),w.layers,
        w.dim,w.experts,w.used,jlong(w.maxExpert),jlong(w.dominant),w.vocabSize,jlong(w.layerBudget),
        w.archId,jlong(chat),jlong(split),jlong(w.typeMask),w.output.type,
        (w.denseEligible?1:0)|(bos?2:0),jlong(w.stateBytes),w.kvLayers,
        denseMatrix(w.output)?jlong(w.output.bytes()):-1};
    auto arr=env->NewLongArray(std::size(fields));
    if(arr) env->SetLongArrayRegion(arr,0,std::size(fields),fields);
    return arr;
}
jlongArray inspection(JNIEnv *env,deep::Archive &&w) {
    using namespace stella::deep;
    Tokenizer verified(std::move(w.vocab));
    uint64_t mask=0;
    for(const auto &entry:w.tensors) {
        const auto id=entry.second.tensor.type;
        mask|=1ull<<(id==PTQ1_0?63:id);
    }
    jlong fields[]={jlong(w.fileBytes),WorkingBytes,Limit,BytesPerToken,Blocks,D,N,K,SliceMaximum,IQ1_S,V,
                    WorkingBytes,2,jlong(Chat::Deep),jlong(Split::Deep),jlong(mask),Q6_K,2,0,Blocks,jlong(rowBytes(Q6_K,D)*V)};
    auto arr=env->NewLongArray(std::size(fields));
    if(arr) env->SetLongArrayRegion(arr,0,std::size(fields),fields);
    return arr;
}
}
BRIDGE(jlongArray,inspect)(JNIEnv *env,jobject,jint fd) {
    try {
        try {
            if(q4Candidate(fd)) return inspection(env,q4::Layout(fd));
            if(deepCandidate(fd)) return inspection(env,deep::Archive({&fd,1},deep::Open::Inspect));
            return inspection(env,Weights(fd,true));
        } catch(const std::runtime_error &reason) {
            try {
                auto values=compat::inspect(fd).fields();
                std::vector<jlong> fields(values.begin(),values.end());
                auto arr=env->NewLongArray(jsize(fields.size()));
                if(arr) env->SetLongArrayRegion(arr,0,jsize(fields.size()),fields.data());
                return arr;
            } catch(const std::exception &other) {
                throw std::runtime_error(std::string(reason.what())+" · "+other.what());
            }
        }
    } catch(const std::exception &e){failure(env,e);return nullptr;}
}

// An empty array requests another bounded range. No memory is mapped or
// allocated for the declared payload size and no weight pointer is followed.
BRIDGE(jlongArray,preview)(JNIEnv *env,jobject,jbyteArray header,jlong size) {
    try {
        int length=env->GetArrayLength(header);
        check(length>=24 && length<=(64<<20) && size>=length,"GGUF 预览长度无效");
        auto data=env->GetByteArrayElements(header,nullptr);
        if(!data) return nullptr;
        struct Release {
            JNIEnv *env;jbyteArray src;jbyte *buf;
            ~Release() {env->ReleaseByteArrayElements(src,buf,JNI_ABORT);}
        } guard{env,header,data};
        Bytes bytes(reinterpret_cast<const byte*>(data),length);
        if(q4::candidate(Mapped(bytes,size)))return inspection(env,q4::Layout(bytes,size));
        if(uint64_t(size)>=deep::DataBytes && uint64_t(size)<=deep::DataBytes+(8ull<<20))
            return inspection(env,deep::Archive(bytes,size));
        return inspection(env,Weights(bytes,size));
    } catch(const ShortIndex &) {return env->NewLongArray(0);}
    catch(const std::exception &e){failure(env,e);return nullptr;}
}
BRIDGE(jstring,formats)(JNIEnv *env,jobject) {
    std::string s;
    for(auto f:stella::formats) s+=std::to_string(f.id)+"="+f.name+"\n";
    return env->NewStringUTF(s.c_str());
}
BRIDGE(jlong,openLlama)(JNIEnv *env,jobject,jint fd,jint context,jint threads,jlong budget,jint chat,jboolean gpu) {
    try {
        check(budget>0,"无效的内存预算");
        Options opt;
        opt.context=context;opt.threads=threads;opt.memoryLimit=uint64_t(budget);
        return registerSession(compat::open(fd,opt,chat,gpu?3:0));
    } catch(const std::exception &e){failure(env,e);return 0;}
}
BRIDGE(jlong,open)(JNIEnv *env,jobject,jint fd,jint context,jint threads,jint cache,
                   jlong budget,jint gpu,jint scratch,jboolean streamWeights,jboolean dotOnly,jint gpuContext,
                   jlong gpuBytes) {
    try {
        Options opt;
        opt.context=context;opt.threads=threads;opt.cacheMiB=cache;
        check(gpu>=0 && gpu<=4 && budget>0 && gpuBytes>=0 && gpuBytes<=budget,"无效的设备配置或内存预算");
        opt.memoryLimit=budget;opt.gpu=gpu==4?Offload::Dense:static_cast<Offload>(gpu);
        opt.portable=gpu==4;
        opt.kvFd=scratch;
        opt.streamWeights=streamWeights;
        if(dotOnly) opt.batchKernel=BatchKernel::Dot;
        opt.gpuContext=gpuContext;
        opt.gpuLimit=uint64_t(gpuBytes);
        opt.batch=16;
        if(q4Candidate(fd)) return registerSession(std::make_shared<q4::TextEngine>(fd,opt));
        if(deepCandidate(fd)) return registerSession(
            std::make_shared<deep::TextEngine>(std::span<const int>(&fd,1),opt));
        return registerSession(std::make_shared<Engine>(fd,opt));
    } catch(const std::exception &e) {failure(env,e);return 0;}
}
BRIDGE(jlongArray,openSuffix)(JNIEnv *env,jobject,jint fd,jint context,jint threads,jint cache,
                    jlong budget,jint scratch,jint cut,jint layers,jint dim,jboolean gpu,jboolean portable) {
    try {
        check(budget>=320ll<<20 && cut>0 && cut<layers,"分层参数或内存预算无效");
        Options opt;
        opt.context=context;opt.threads=threads;opt.cacheMiB=cache;opt.memoryLimit=budget;
        opt.streamWeights=true;opt.kvFd=scratch;opt.cut=cut;opt.suffix=true;opt.batch=16;
        if(gpu) {
            opt.gpu=Offload::Dense;opt.gpuContext=context;opt.portable=portable;
            opt.gpuLimit=uint64_t(budget)-(256ull<<20);
        }
        auto worker=std::make_shared<Engine>(fd,opt);
        check(worker->weights().layers==layers && worker->weights().dim==dim,"模型层数或宽度已变化");
        jlongArray out=env->NewLongArray(3);
        if(!out) return nullptr;
        jlong fields[]={registerSession(worker),jlong(worker->weightBytes()),jlong(worker->sessionKvBytes())};
        env->SetLongArrayRegion(out,0,3,fields);
        if(env->ExceptionCheck()) {
            std::lock_guard lock(guard);
            sessions.erase(fields[0]);
            return nullptr;
        }
        return out;
    } catch(const std::exception &e) {failure(env,e);return nullptr;}
}
BRIDGE(void,suffixStep)(JNIEnv *env,jobject,jlong id,jint pos,jint count,jbyteArray input,jbyteArray output) {
    try {
        static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
        auto worker=std::dynamic_pointer_cast<Engine>(acquire(id));
        check(worker && count>=1 && count<=16 && input && output,"后段请求无效");
        const int width=worker->weights().dim;
        const int size=width*count,returned=env->GetArrayLength(output);
        check(env->GetArrayLength(input)==size*4 && (returned==0 || returned==width*4),
              "后段向量长度不匹配");
        Floats rows(size),last(returned/4);
        env->GetByteArrayRegion(input,0,size*4,reinterpret_cast<jbyte*>(rows.data()));
        if(env->ExceptionCheck()) return;
        worker->suffixStep(pos,count,rows,last);
        if(returned) env->SetByteArrayRegion(output,0,returned,reinterpret_cast<jbyte*>(last.data()));
    } catch(const Cancelled &) {failure(env,std::runtime_error("已停止分层推理"));}
      catch(const std::exception &e) {failure(env,e);}
}
BRIDGE(jstring,backend)(JNIEnv *env,jobject,jlong id) {
    try {return env->NewStringUTF(acquire(id)->backend().c_str());}
    catch(const std::exception &e){failure(env,e);return nullptr;}
}
BRIDGE(void,stop)(JNIEnv *,jobject,jlong id) {
    std::lock_guard lock(guard);
    auto it=sessions.find(id);
    if(it!=sessions.end()) it->second->cancel=true;
}
BRIDGE(void,close)(JNIEnv *,jobject,jlong id) {
    std::shared_ptr<Session> toRelease;
    {
        std::lock_guard lock(guard);
        auto it=sessions.find(id);
        if(it!=sessions.end()) {toRelease=std::move(it->second);sessions.erase(it);}
    }
    if(toRelease) toRelease->cancel=true;
}
BRIDGE(void,reset)(JNIEnv *env,jobject,jlong id) {
    try {acquire(id)->clear();}
    catch(const std::exception &e){failure(env,e);}
}
BRIDGE(jdoubleArray,generate)(JNIEnv *env,jobject,jlong id,jbyteArray data,jintArray offsets,
                              jint limit,jfloat temperature,jint seed,jfloat topP,jobject listener) {
    try {
        auto e=acquire(id);
        e->cancel=false;
        int n=env->GetArrayLength(data),m=env->GetArrayLength(offsets);
        check(n<=(16<<20) && m<=(4<<20),"文本过长");
        std::vector<byte> bytes(n);
        std::vector<int> cuts(m);
        env->GetByteArrayRegion(data,0,n,reinterpret_cast<jbyte*>(bytes.data()));
        env->GetIntArrayRegion(offsets,0,m,cuts.data());
        auto ids=e->encode(bytes,cuts);
        auto cls=env->GetObjectClass(listener);
        auto fn=env->GetMethodID(cls,"onBytes","([BIIIDI)Z");
        if(!fn) return nullptr;
        auto u=e->generate(ids,limit,temperature,uint32_t(seed),
          [&](std::string_view portion,int progress,const Usage &now) {
            if(env->ExceptionCheck()){e->cancel=true;return;}
            auto chunk=env->NewByteArray(jsize(portion.size()));
            if(!chunk) {e->cancel=true;return;}
            if(!portion.empty()) env->SetByteArrayRegion(chunk,0,jsize(portion.size()),
                                                reinterpret_cast<const jbyte*>(portion.data()));
            bool more=env->CallBooleanMethod(listener,fn,chunk,progress,now.prompt,now.generated,now.speed(),now.layer);
            env->DeleteLocalRef(chunk);
            if(!more || env->ExceptionCheck()) e->cancel=true;
          },topP);
        if(env->ExceptionCheck()) return nullptr;
        jdouble v[]={double(u.prompt),double(u.reused),double(u.generated),u.prefill,u.first,u.speed(),u.p95,
            double(u.hits),double(u.calls),double(u.readBytes),double(u.cacheBytes),double(u.cancelled),
            double(u.ended),double(u.gpuCalls),double(u.kvStorageBytes)};
        auto arr=env->NewDoubleArray(std::size(v));
        if(arr) env->SetDoubleArrayRegion(arr,0,std::size(v),v);
        return arr;
    } catch(const std::exception &e) {failure(env,e);return nullptr;}
}
