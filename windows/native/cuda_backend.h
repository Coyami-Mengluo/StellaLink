#pragma once
#include "dense.h"
#include "engine.h"

namespace stella {class ExpertCache;}

namespace stella::cuda {
struct Device {
    int id=-1,major=0,minor=0,driver=0;
    std::string name;
    uint64_t budget=0;
};
Device detect();
struct WeightStream {
    ExpertCache &cache;
    std::atomic_bool &cancel;
    int residentEnd=0;
    uint64_t capacity=0,resident=0;
    Usage stats{};
};
std::unique_ptr<DenseGpu> create(const Weights &w,int context,int batch,uint64_t limit,int cut,bool suffix,
                                 WeightStream *stream=nullptr);
} // namespace stella::cuda
