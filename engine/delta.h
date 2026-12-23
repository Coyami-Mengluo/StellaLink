#pragma once
#include "math.h"

namespace stella {
// A recurrent layer owns one fixed-size state per head, not one per token.
// Scratch matrices are reused by all recurrent layers in a forward pass.
class DeltaNet {
    struct State {Floats history,matrix;};
    std::vector<State> states;
    Floats mixed,z,alpha,beta,result;
public:
    std::span<float> matrix(int layer) {return states.at(layer).matrix;}
    std::span<float> history(int layer) {return states.at(layer).history;}
    void init(const Weights &w,int batch);
    void apply(const Weights &w,int index,int pos,int n,const float *input,float *output,Math &math);
};
}
