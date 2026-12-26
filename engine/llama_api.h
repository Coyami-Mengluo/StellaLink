#pragma once
#include "gguf.h"
#include <llama.h>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace stella::compat {
// Resolve the pinned C ABI lazily. An unavailable plugin never prevents
// the regular engine or the layer server from starting.
namespace modules {
#ifdef _WIN32
using Module=HMODULE;
inline Module open(const char *name) {
    HMODULE self=nullptr;
    auto flags=GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if(!GetModuleHandleExW(flags,reinterpret_cast<LPCWSTR>(&open),&self)) return nullptr;
    std::wstring path(32768,L'\0');
    auto len=GetModuleFileNameW(self,path.data(),DWORD(path.size()));
    if(!len || len>=path.size()) return nullptr;
    path.resize(len);
    path.resize(path.find_last_of(L"\\/")+1);
    path+=L"llama\\";
    while(*name) path.push_back(static_cast<wchar_t>(*name++));
    path+=L".dll";
    return LoadLibraryExW(path.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
}
inline auto symbol(Module mod,const char *name) {return GetProcAddress(mod,name);}
inline void release(Module mod) {FreeLibrary(mod);}
#else
using Module=void*;
inline Module open(const char *name) {
    auto file=std::string("lib")+name+".so";
    return dlopen(file.c_str(),RTLD_NOW|RTLD_LOCAL);
}
inline void *symbol(Module mod,const char *name) {return dlsym(mod,name);}
inline void release(Module mod) {dlclose(mod);}
#endif
template<typename T> T resolve(Module module,const char *key) {
    auto proc=module?symbol(module,key):nullptr;
    if(!proc) throw std::runtime_error(std::string("llama.cpp 组件缺失或版本不匹配 · ")+key);
    return reinterpret_cast<T>(proc);
}
} // namespace modules

#define STELLA_LLAMA_FUNCTIONS(F) \
    F(base,ggml_backend_reg_dev_count) F(base,ggml_backend_reg_dev_get) F(base,ggml_backend_dev_type) \
    F(base,ggml_backend_dev_memory) F(base,ggml_backend_dev_description) F(base,ggml_log_set) \
    F(ggml,ggml_backend_register) F(core,llama_backend_init) F(core,llama_log_set) \
    F(core,llama_model_default_params) F(core,llama_model_load_from_file_ptr) F(core,llama_model_free) \
    F(core,llama_model_get_vocab) F(core,llama_vocab_n_tokens) F(core,llama_model_meta_val_str) \
    F(core,llama_model_n_layer) F(core,llama_model_n_embd) F(core,llama_model_n_ctx_train) \
    F(core,llama_model_has_decoder) F(core,llama_model_has_encoder) F(core,llama_model_is_hybrid) \
    F(core,llama_model_is_recurrent) F(core,llama_model_chat_template) F(core,llama_chat_apply_template) \
    F(core,llama_context_default_params) F(core,llama_init_from_model) F(core,llama_free) \
    F(core,llama_batch_ext_init) F(core,llama_batch_ext_free) F(core,llama_batch_ext_clear) \
    F(core,llama_batch_ext_add_token) F(core,llama_batch_ext_set_output_logits) F(core,llama_batch_ext_set_pos) \
    F(core,llama_process) F(core,llama_get_logits_ith) F(core,llama_get_memory) F(core,llama_memory_clear) \
    F(core,llama_memory_seq_rm) F(core,llama_tokenize) F(core,llama_token_to_piece) F(core,llama_vocab_is_eog) \
    F(core,llama_vocab_bos) F(core,llama_vocab_eos) F(core,llama_vocab_get_add_bos) \
    F(core,llama_model_size)

class Api {
    using Module=modules::Module;
    using Start=ggml_backend_reg_t(*)();
    using Score=int(*)();
    Module base=nullptr,ggml=nullptr,core=nullptr,cpu=nullptr;
    std::mutex lock;
    struct Plugin {bool tried=false;ggml_backend_reg_t reg=nullptr;};
    Plugin cuda,vulkan;
    static void quiet(ggml_log_level,const char *,void *) {}
    void loadCpu() {
        // Only explicitly packaged CPU variants are considered. Do not scan
        // the current directory or a model's folder for executable code.
#ifdef _WIN32
        const char *variants[]={"alderlake","haswell","x64"};
#else
        const char *variants[]={"android_armv9.2_2","android_armv9.2_1","android_armv9.0_1",
            "android_armv8.6_1","android_armv8.2_2","android_armv8.2_1","android_armv8.0_1"};
#endif
        int best=-1;
        for(auto tag:variants) {
            auto handle=modules::open((std::string("ggml-cpu-")+tag).c_str());
            if(!handle) continue;
            auto score=reinterpret_cast<Score>(modules::symbol(handle,"ggml_backend_score"));
            int value=score?score():0;
            if(value>0 && value>best) {
                if(cpu) modules::release(cpu);
                best=value;cpu=handle;cpuName=tag;
            } else modules::release(handle);
        }
        check(cpu,"llama.cpp 缺少与处理器匹配的 CPU 模块");
        auto reg=modules::resolve<Start>(cpu,"ggml_backend_init")();
        check(reg!=nullptr,"llama.cpp CPU 初始化失败");
        ggml_backend_register(reg);
    }
    Api() {
        base=modules::open("ggml-base");
        ggml=modules::open("ggml");
        core=modules::open("llama");
        if(!base || !ggml || !core) {
            if(core) modules::release(core);
            if(ggml) modules::release(ggml);
            if(base) modules::release(base);
#ifdef _WIN32
            throw std::runtime_error("请完整解压 Windows 版，并检查 VC++ x64 运行库及 llama 目录");
#else
            throw std::runtime_error("llama.cpp 组件不可用，请安装完整的 arm64 版");
#endif
        }
#define IMPORT(lib,func) func=modules::resolve<decltype(func)>(lib,#func);
        STELLA_LLAMA_FUNCTIONS(IMPORT)
#undef IMPORT
        ggml_log_set(quiet,nullptr);
        llama_log_set(quiet,nullptr);
        loadCpu();
        llama_backend_init();
    }
public:
    std::string cpuName;
    static Api &get() {static Api api;return api;}
    // Keep registered modules alive for the process lifetime. Models, memory
    // mappings, samplers and device buffers remain per-session resources.
    ggml_backend_dev_t graphics(bool preferCuda,size_t &bytes) {
        std::lock_guard guard(lock);
        auto &plugin=preferCuda?cuda:vulkan;
        if(!plugin.tried) {
            plugin.tried=true;
            auto handle=modules::open(preferCuda?"ggml-cuda":"ggml-vulkan");
            if(handle) {
                auto init=reinterpret_cast<Start>(modules::symbol(handle,"ggml_backend_init"));
                if(init) plugin.reg=init();
                if(plugin.reg) ggml_backend_register(plugin.reg);
                else modules::release(handle);
            }
        }
        if(!plugin.reg) return nullptr;
        ggml_backend_dev_t selected=nullptr;
        bool discrete=false;
        size_t count=ggml_backend_reg_dev_count(plugin.reg);
        for(size_t i=0;i<count;i++) {
            auto dev=ggml_backend_reg_dev_get(plugin.reg,i);
            auto type=ggml_backend_dev_type(dev);
            bool dedicated=type==GGML_BACKEND_DEVICE_TYPE_GPU;
            if(!dedicated && (discrete || type!=GGML_BACKEND_DEVICE_TYPE_IGPU)) continue;
            size_t freeBytes=0,total=0;
            ggml_backend_dev_memory(dev,&freeBytes,&total);
            size_t budget=std::min(freeBytes,total)*4/5;
            if(!selected || (dedicated && !discrete) || budget>bytes) {
                selected=dev;discrete=dedicated;bytes=budget;
            }
        }
        return selected;
    }
#define DECLARE(lib,func) decltype(&::func) func=nullptr;
    STELLA_LLAMA_FUNCTIONS(DECLARE)
#undef DECLARE
};
#undef STELLA_LLAMA_FUNCTIONS
} // namespace stella::compat
