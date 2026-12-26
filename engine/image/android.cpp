#include <jni.h>
#include <thread>
#include <filesystem>
#include "render.h"

namespace {
using namespace picture;
struct Android final : Listener {
    const std::thread::id owner=std::this_thread::get_id();
    JNIEnv* env;
    jobject observer;
    jmethodID notify;
    jintArray result=nullptr;
    Android(JNIEnv* e,jobject obj):env(e),observer(obj) {
        auto cls=env->GetObjectClass(observer);
        notify=env->GetMethodID(cls,"progress","(Ljava/lang/String;II)V");
        env->DeleteLocalRef(cls);
    }
    void progress(const char* stage,int done,int total) override {
        if (std::this_thread::get_id()!=owner || !notify || env->ExceptionCheck()) return;
        auto name=env->NewStringUTF(stage);
        if (name) {
            env->CallVoidMethod(observer,notify,name,done,total);
            env->DeleteLocalRef(name);
        }
    }
    void pixels(const uint8_t* rgb,int width,int height) override {
        if (env->ExceptionCheck()) return;
        result=env->NewIntArray(width*height);
        if (!result) return;
        std::array<jint,2048> row{};
        for (int y=0;y<height;y++) {
            for (int x=0;x<width;x++,rgb+=3)
                row[x]=jint(0xff000000u | (rgb[0]<<16) | (rgb[1]<<8) | rgb[2]);
            env->SetIntArrayRegion(result,y*width,width,row.data());
            if (env->ExceptionCheck()) return;
        }
    }
};
}

extern "C" JNIEXPORT jintArray JNICALL
Java_io_stellalink_app_ImageNative_render(JNIEnv* env,jobject observer,jobjectArray values,jintArray numbers) {
    try {
        if (env->GetArrayLength(values)!=picture::Fields || env->GetArrayLength(numbers)!=picture::Settings)
            throw std::invalid_argument("Wrong image protocol version");
        picture::Request request;
        env->GetIntArrayRegion(numbers,0,picture::Settings,request.n.data());
        if (env->ExceptionCheck()) return nullptr;
        for (int i=0;i<picture::Fields;i++) {
            auto raw=static_cast<jbyteArray>(env->GetObjectArrayElement(values,i));
            if (!raw) throw std::invalid_argument("Missing field");
            int size=env->GetArrayLength(raw);
            if (size>32768) throw std::invalid_argument("Image parameter too long");
            auto& s=request.text[i];
            s.resize(size);
            if (size) env->GetByteArrayRegion(raw,0,size,reinterpret_cast<jbyte*>(s.data()));
            env->DeleteLocalRef(raw);
            if (env->ExceptionCheck()) return nullptr;
        }
        if (request.n[picture::Split]==2) {
            // Android aliases /data/user/0 and /data/data. Canonicalise the private
            // parent only, without resolving its descriptor-backed component files.
            auto& folder=request.text[picture::Model];
            folder=std::filesystem::canonical(folder).u8string();
        }
        Android output(env,observer);
        if (!env->ExceptionCheck()) picture::generate(request,output);
        return output.result;
    } catch (const std::exception& e) {
        if (!env->ExceptionCheck()) {
            std::string message=e.what();
            // Engine diagnostics are UTF-8. JNI ThrowNew expects modified UTF-8.
            for (auto& ch : message) if (static_cast<unsigned char>(ch)>=128) ch='?';
            env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),message.c_str());
        }
    } catch (...) {
        if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),"Image engine failed");
    }
    return nullptr;
}

