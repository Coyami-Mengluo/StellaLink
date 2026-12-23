#pragma once
#include "math.h"
#include <memory>
#include <span>

namespace stella {
enum class Offload : int { None=0, Vulkan=1, Graph=2, Dense=3 };
uint64_t extraBudget(const Tensor &output,Offload backend);
struct Projection {
    virtual ~Projection()=default;
    virtual void run(std::span<const Act> x,float *out)=0;
    virtual uint64_t bytes() const=0;
    virtual std::string label() const=0;
    static std::unique_ptr<Projection> make(const Tensor &output,Offload backend,Math &math);
};
std::unique_ptr<Projection> vulkanHead(const Tensor &t,uint64_t budget,bool basic);
}
