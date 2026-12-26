#pragma once
#include "dense_lut.h"
#include "third_party/iq_tables.h"
#include "third_party/iq_more.h"
#include <cstring>

namespace stella {
// Identical packed lookup tables for the Vulkan and CUDA weight readers.
inline void denseTables(uint32_t *dst) {
    std::memcpy(dst+STELLA_SIGNS,iq::ksigns_iq2xs,sizeof(iq::ksigns_iq2xs));
    std::memcpy(dst+STELLA_NL,iq::kvalues_iq4nl,sizeof(iq::kvalues_iq4nl));
    std::memcpy(dst+STELLA_FP4,iq::kvalues_fp4,sizeof(iq::kvalues_fp4));
    std::memcpy(dst+STELLA_IQ3S,iq::iq3s_grid,sizeof(iq::iq3s_grid));
    std::memcpy(dst+STELLA_IQ3XXS,iq::iq3xxs_grid,sizeof(iq::iq3xxs_grid));
    std::memcpy(dst+STELLA_IQ2S,iq::iq2s_grid,sizeof(iq::iq2s_grid));
    std::memcpy(dst+STELLA_IQ2XS,iq::iq2xs_grid,sizeof(iq::iq2xs_grid));
    std::memcpy(dst+STELLA_IQ2XXS,iq::iq2xxs_grid,sizeof(iq::iq2xxs_grid));
    std::memcpy(dst+STELLA_IQ1S,iq::iq1s_grid,sizeof(iq::iq1s_grid));
}
} // namespace stella
