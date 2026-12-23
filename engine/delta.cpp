#include "delta.h"
#include <algorithm>
#include <cmath>

namespace stella {
namespace {
float sigmoid(float x) {return 1.f/(1.f+std::exp(-x));}
float softplus(float x) {return std::max(0.f,x)+std::log1p(std::exp(-std::abs(x)));}
}
void DeltaNet::init(const Weights &w,int batch) {
    if(!w.interval) return;
    states.resize(w.layers);
    mixed.resize(batch*w.channels());
    z.resize(batch*w.inner());result.resize(z.size());
    alpha.resize(batch*w.valueGroups);beta.resize(alpha.size());
    for(int i=0;i<w.layers;i++) if(w.blocks[i].kvIndex<0) {
        states[i].matrix.resize(size_t(w.inner())*w.stateDim);
        states[i].history.resize(w.channels()*(w.convWidth-1));
    }
}

void DeltaNet::apply(const Weights &w,int index,int pos,int n,const float *input,float *output,Math &math) {
    const auto &a=w.blocks[index].linear;
    auto &[history,state]=states[index];
    if(!pos) {
        std::fill(history.begin(),history.end(),0.f);
        std::fill(state.begin(),state.end(),0.f);
    }
    const int channels=w.channels(),width=w.convWidth,groups=w.valueGroups;
    const int d=w.stateDim,kd=w.keyGroups*d;
    math.linear(a.qkv,input,mixed.data(),n);
    math.linear(a.z,input,z.data(),n);
    math.linear(a.alpha,input,alpha.data(),n);
    math.linear(a.beta,input,beta.data(),n);
    // Depthwise causal convolution. Persist the *raw* projected history.
    math.pool.parallel(channels,[&](int lo,int hi) {
        for(int j=lo;j<hi;j++) {
            float *past=history.data()+j*(width-1);
            const float *kernel=a.conv.fp()+j*width;
            for(int s=0;s<n;s++) {
                float &raw=mixed[s*channels+j];
                float v=dot(past,kernel,width-1)+raw*kernel[width-1];
                for(int a=1;a<width-1;a++) past[a-1]=past[a];
                past[width-2]=raw;
                raw=v*sigmoid(v);
            }
        }
    });
    const float queryScale=1.f/std::sqrt(float(d));
    for(int s=0;s<n;s++) {
        float *q=mixed.data()+s*channels;
        for(int j=0;j<2*kd;j+=d) {
            float scale=(j<kd?queryScale:1.f)/std::sqrt(dot(q+j,q+j,d)+w.epsilon);
            for(int x=0;x<d;x++) q[j+x]*=scale;
        }
    }
    // Store the transpose of the K x V state so each value channel is
    // a contiguous dot product. Tokens within a head are sequential.
    math.pool.parallel(groups,[&](int lo,int hi) {
        for(int h=lo;h<hi;h++) {
            auto matrix=state.data()+size_t(h)*d*d;
            int kh=h%w.keyGroups;
            for(int s=0;s<n;s++) {
                const auto data=mixed.data()+s*channels;
                const float *q=data+kh*d,*k=q+kd,*v=data+2*kd+h*d;
                const int at=s*groups+h;
                float decay=std::exp(a.a.fp()[h]*softplus(alpha[at]+a.dt.fp()[h]));
                float rate=sigmoid(beta[at]);
                float *y=result.data()+at*d;
                for(int c=0;c<d;c++) {
                    auto row=matrix+c*d;
                    float change=rate*(v[c]-decay*dot(row,k,d));
                    for(int i=0;i<d;i++) row[i]=decay*row[i]+change*k[i];
                    y[c]=dot(row,q,d);
                }
                rms(y,a.norm.fp(),y,d,w.epsilon);
                for(int i=0;i<d;i++) {
                    float gate=z[at*d+i];
                    y[i]*=gate*sigmoid(gate);
                }
            }
        }
    });
    math.linear(a.out,result.data(),output,n);
}
} // namespace stella
