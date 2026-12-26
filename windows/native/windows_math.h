#pragma once
#include "math.h"
#include <immintrin.h>

namespace stella::desktop {
inline float sum8(__m256 x) {
    auto pair=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    pair=_mm_add_ps(pair,_mm_movehl_ps(pair,pair));
    return _mm_cvtss_f32(_mm_add_ss(pair,_mm_shuffle_ps(pair,pair,1)));
}
inline float dotAvx(const float *a,const float *b,int n) {
    __m256 s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
    int k=0;
    for(;k+32<=n;k+=32) {
        s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+k),_mm256_loadu_ps(b+k),s0);
        s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+k+8),_mm256_loadu_ps(b+k+8),s1);
        s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+k+16),_mm256_loadu_ps(b+k+16),s2);
        s3=_mm256_fmadd_ps(_mm256_loadu_ps(a+k+24),_mm256_loadu_ps(b+k+24),s3);
    }
    float sum=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
    for(;k<n;k++) sum+=a[k]*b[k];
    return sum;
}
// Decode each 34-byte Q8_0 block directly into registers for one-token
// decoding. Batched prefill shares a decoded row across all prompt tokens.
inline __m256 expand8(const byte *p,__m256 scale) {
    auto bytes=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)),scale);
}
inline void linearQ8(const Tensor &w,int begin,int end,const float *x,int batch,float *out) {
    thread_local Floats row;
    if(batch>1) row.resize(w.cols);
    for(int r=begin;r<end;r++) {
        const byte *p=w.data+size_t(r)*w.stride;
        auto s0=_mm256_setzero_ps(),s1=s0,s2=s0,s3=s0;
        for(int i=0;i<w.cols;i+=32,p+=34) {
            auto scale=_mm256_set1_ps(readHalf(p));
            auto a=expand8(p+2,scale),b=expand8(p+10,scale);
            auto c=expand8(p+18,scale),d=expand8(p+26,scale);
            if(batch==1) {
                s0=_mm256_fmadd_ps(a,_mm256_loadu_ps(x+i),s0);
                s1=_mm256_fmadd_ps(b,_mm256_loadu_ps(x+i+8),s1);
                s2=_mm256_fmadd_ps(c,_mm256_loadu_ps(x+i+16),s2);
                s3=_mm256_fmadd_ps(d,_mm256_loadu_ps(x+i+24),s3);
            } else {
                _mm256_storeu_ps(row.data()+i,a);
                _mm256_storeu_ps(row.data()+i+8,b);
                _mm256_storeu_ps(row.data()+i+16,c);
                _mm256_storeu_ps(row.data()+i+24,d);
            }
        }
        if(batch==1)
            out[r]=sum8(_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3)));
        else for(int j=0;j<batch;j++) out[j*w.rows+r]=dotAvx(row.data(),x+j*w.cols,w.cols);
    }
}
} // namespace stella::desktop
