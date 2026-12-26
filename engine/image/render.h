#pragma once
#include "stable-diffusion.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace picture {
// Fixed fields shared by the desktop worker and the Android service. No arbitrary
// backend options, scripts, URLs, or file names may be supplied by a prompt.
enum Field { Model, ClipL, ClipG, T5, Llm, Vae, Lora, Positive, Negative, Backend, Sampler, Schedule, Fields };
enum Setting { Width, Height, Steps, Seed, Cfg, Threads, Split, Ram, Vram, Tiled, LoraScale, Guidance, Settings };
struct Request {
    std::array<std::string,Fields> text;
    std::array<int32_t,Settings> n{};
    void validate() const {
        for (const auto& value : text)
            if (value.size() > 32768 || value.find('\0') != std::string::npos)
                throw std::invalid_argument("Invalid input text");
        if (text[Model].empty() || text[Positive].empty() ||
            (text[Backend]!="cpu" && text[Backend]!="cuda0" && text[Backend]!="vulkan0") ||
            n[Width]<128 || n[Width]>2048 || n[Width]%16 || n[Height]<128 || n[Height]>2048 || n[Height]%16 ||
            n[Steps]<1 || n[Steps]>150 || n[Seed]<0 || n[Threads]<1 || n[Threads]>128 ||
            n[Cfg]<0 || n[Cfg]>3000 || n[LoraScale]<-200 || n[LoraScale]>200 ||
            n[Guidance]<0 || n[Guidance]>3000 || n[Ram]<0 || n[Vram]<0)
            throw std::invalid_argument("Invalid model, prompt or generation parameters");
    }
};
struct Listener {
    virtual ~Listener() = default;
    virtual void progress(const char*,int,int) = 0;
    virtual void pixels(const uint8_t*,int,int) = 0;
};
inline void check(sd_status_t status) {
    if (status==SD_STATUS_OK) return;
    auto error=sd_get_last_error();
    throw std::runtime_error(error && *error ? std::string(error).substr(0,600) : "Image engine failed");
}
inline bool allow(const char* path, sd_dgl_file_access_t access, void* user) {
    if (access!=SD_DGL_FILE_READ_MODEL || !path || !*path) return false;
    const auto& paths=static_cast<const Request*>(user)->text;
    if (static_cast<const Request*>(user)->n[Split]==2) {
        // A private directory of aliases for Diffusers' separate SD components.
        // The loader also probes two absent indices and the optional second CLIP.
        try {
            std::string candidate(path);
            std::string folder(paths[Model]);
#ifdef _WIN32
            std::replace(candidate.begin(),candidate.end(),'\\','/');
            std::replace(folder.begin(),folder.end(),'\\','/');
#endif
            if (candidate==folder) return true;
            for (auto name : {"unet/diffusion_pytorch_model.safetensors","vae/diffusion_pytorch_model.safetensors",
                              "text_encoder/model.safetensors","text_encoder_2/model.safetensors",
                              "model_index.json","model.safetensors.index.json"})
                if (candidate==folder+"/"+name) return true;
        } catch (...) { return false; }
    }
    return std::find(paths.begin(),paths.begin()+Lora+1,path)!=paths.begin()+Lora+1;
}
inline void on_progress(const sd_generation_progress_t* event,void* user) {
    if (!event || !event->stage) return;
    int done=int(std::clamp<int64_t>(event->completed,0,INT32_MAX));
    int total=int(std::clamp<int64_t>(event->total,0,INT32_MAX));
    if (std::strcmp(event->stage,"loading")==0 && total>100 && done!=total && done%50) return;
    // Upstream's detail field may contain a path or prompt. Forward stage and counts only.
    try { static_cast<Listener*>(user)->progress(event->stage,done,total); } catch (...) {}
}
inline std::string gib(int mib) {
    // The process locale may use a comma as a decimal separator.
    return std::to_string(mib/1024)+"."+std::to_string(10000+(mib%1024)*10000/1024).substr(1);
}
inline void generate(const Request& request,Listener& output) {
    request.validate();
    const auto& t=request.text;
    const auto& n=request.n;
    sd_set_log_callback([](sd_log_level_t,const char*,void*){},nullptr,false);
    using Opt=std::unique_ptr<sd_opt_t,decltype(&sd_opt_free)>;
    Opt context(sd_ctx_opt_create(),sd_opt_free),image(sd_img_gen_opt_create(),sd_opt_free);
    if (!context || !image) throw std::bad_alloc();
    auto* c=context.get();
    auto* g=image.get();
    output.progress("preparing",0,0);
    check(sd_opt_set_string(c,n[Split]==1?"diffusion_model_path":"model_path",t[Model].c_str()));
    const char* extra[]={"clip_l_path","clip_g_path","t5xxl_path","llm_path","vae_path"};
    for (int field=ClipL;field<=Vae;field++)
        if (n[Split]!=2 && !t[field].empty()) check(sd_opt_set_string(c,extra[field-ClipL],t[field].c_str()));
    check(sd_opt_set_string(c,"backend",t[Backend].c_str()));
    check(sd_opt_set_int(c,"n_threads",n[Threads]));
    check(sd_opt_set_bool(c,"enable_mmap",true));
    check(sd_opt_set_bool(c,"run_once",true));
    if (n[Ram]) check(sd_opt_set_string(c,"max_ram",gib(n[Ram]).c_str()));
    if (n[Vram] && t[Backend]!="cpu") check(sd_opt_set_string(c,"max_vram",gib(n[Vram]).c_str()));
    sd_ctx_t* raw=nullptr;
    auto status=sd_ctx_create(c,&raw);
    std::unique_ptr<sd_ctx_t,decltype(&sd_ctx_free)> engine(raw,sd_ctx_free);
    check(status);
    if (!raw) throw std::runtime_error("No image context");
    check(sd_ctx_set_file_access_callback(raw,allow,const_cast<Request*>(&request)));
    check(sd_ctx_set_progress_callback(raw,on_progress,&output,nullptr));
    check(sd_opt_set_string(g,"prompt",t[Positive].c_str()));
    if (!t[Negative].empty()) check(sd_opt_set_string(g,"negative_prompt",t[Negative].c_str()));
    check(sd_opt_set_int(g,"width",n[Width]));
    check(sd_opt_set_int(g,"height",n[Height]));
    check(sd_opt_set_int(g,"seed",n[Seed]));
    check(sd_opt_set_int(g,"sample.steps",n[Steps]));
    check(sd_opt_set_float(g,"sample.guidance.txt_cfg",n[Cfg]/100.0));
    if (n[Guidance]) check(sd_opt_set_float(g,"sample.guidance.distilled_guidance",n[Guidance]/100.0));
    if (!t[Sampler].empty()) check(sd_opt_set_string(g,"sample.method",t[Sampler].c_str()));
    if (!t[Schedule].empty()) check(sd_opt_set_string(g,"sample.scheduler",t[Schedule].c_str()));
    if (n[Tiled]) check(sd_opt_set_bool(g,"vae_tiling.enabled",true));
    if (!t[Lora].empty()) {
        sd_lora_t item{false,n[LoraScale]/100.f,t[Lora].c_str()};
        check(sd_opt_set_loras(g,"loras",&item,1));
    }
    sd_result_t* result=nullptr;
    status=sd_generate_image(raw,g,&result);
    std::unique_ptr<sd_result_t,decltype(&sd_result_free)> owned(result,sd_result_free);
    check(status);
    if (!result || sd_result_get_image_count(result)!=1) throw std::runtime_error("Image was not generated");
    auto* tensor=sd_result_get_image(result,0);
    if (!tensor || sd_tensor_type(tensor)!=SD_TENSOR_U8 || sd_tensor_rank(tensor)!=3 ||
        sd_tensor_dim(tensor,0)!=3 || sd_tensor_dim(tensor,1)!=n[Width] || sd_tensor_dim(tensor,2)!=n[Height] ||
        sd_tensor_byte_size(tensor)!=size_t(n[Width])*n[Height]*3 || !sd_tensor_data(tensor))
        throw std::runtime_error("Invalid output dimensions");
    output.pixels(static_cast<const uint8_t*>(sd_tensor_data(tensor)),n[Width],n[Height]);
}
}
