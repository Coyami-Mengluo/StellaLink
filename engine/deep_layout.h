#pragma once
#include <cstdint>

namespace stella::deep {
// Unsloth DeepSeek-V4.1-Flash-1214 UD-IQ1_S, GGUF v3.
inline constexpr uint64_t Sizes[]={5782365,49120285760,48899707968,24358546240,110595290592};
inline constexpr int Counts[]={0,464,391,187,1};
inline constexpr uint64_t LayerEnd=3884952896;
inline constexpr uint64_t TensorCount=1043;
inline constexpr uint64_t DataBytes=(Sizes[1]-29504)+(Sizes[2]-25664)+(Sizes[3]-13376)+(Sizes[4]-192);
}
