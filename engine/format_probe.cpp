// Cross-compile with STELLA_PHONE_TOOLS. Only execute on arm64 Android.
#include "format_samples.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace stella;
using namespace stella::samples;
namespace {
// Reproducible on the test phone. Hash FP32 values after independent GGML
// dequantization, or direct numeric conversion for scalar and Q8_1 formats.
uint64_t expected(Type type) {
    switch(type) {
        case F32: return 0x97b940d77f8f101eull;
        case F16: return 0x420187e1bb16c325ull;
        case Q4_0: return 0x44f08fbc8d387325ull;
        case Q4_1: return 0x9889c3407675e225ull;
        case Q5_0: return 0x15db059e0c037b25ull;
        case Q5_1: return 0x2d7b211ee9f49d65ull;
        case Q8_0: return 0x23799af298306365ull;
        case Q8_1: return 0x2d0ce446ddb5e8a5ull;
        case Q2_K: return 0x7884c9bcef305d85ull;
        case Q3_K: return 0xa1405120877d8f25ull;
        case Q4_K: return 0x4f2424c5e37e26b1ull;
        case Q5_K: return 0xecd2406dba6c6a86ull;
        case Q6_K: return 0xa360bfb2b57e3aafull;
        case Q8_K: return 0xd094d03d2c1414ceull;
        case IQ2_XXS: return 0x8f93be68cc2bce8dull;
        case IQ2_XS: return 0x8b70b73fc04a1595ull;
        case IQ3_XXS: return 0xc242085b4e101215ull;
        case IQ1_S: return 0x0d73dc1ed069c8c5ull;
        case IQ4_NL: return 0x4b00efac0680c3e5ull;
        case IQ3_S: return 0x2f5c95b9bf3869c5ull;
        case IQ2_S: return 0x2dbae09d504973a9ull;
        case IQ4_XS: return 0xce505af6c667ce01ull;
        case I8: return 0x2fddbe6728202325ull;
        case I16: return 0xaccac6dc98d3fd25ull;
        case I32: return 0x455a036f2410599dull;
        case I64: return 0x1cb3545355ba2bd8ull;
        case F64: return 0x1fd98ad04b19c592ull;
        case IQ1_M: return 0xd72a16355d4c05c5ull;
        case BF16: return 0x5c30c6e5be812325ull;
        case TQ1_0: return 0x07051a0bde240325ull;
        case TQ2_0: return 0x058804ac96046325ull;
        case MXFP4: return 0x7d67c260b5ec2325ull;
        case NVFP4: return 0xefd43e8d5f782325ull;
        case Q1_0: return 0x62f28c2f9f64a325ull;
        case Q2_0: return 0x044b0f1ad99a4325ull;
        case F8_E4M3: return 0xbc6796f31abc2325ull;
        case PTQ1_0: return 0x678652a9c1908325ull;
    }
    return 0;
}
}
int main() {
    setvbuf(stdout,nullptr,_IONBF,0);
    Math scalar(1,true),dotOnly(3,false,true,BatchKernel::Dot),autoSelect(3);
    int count=0,compared=0,bad=0;
    double worst=0;
    for(auto f:formats) {
        auto bytes=matrix(f);
        Tensor t{bytes.data(),f.id,cols,rows,1,rowBytes(f.id,cols)};
        check(t.bytes()==bytes.size(),"row size mismatch");
        Floats decoded(rows*cols);
        for(int r=0;r<rows;r++) unpack(t,r,decoded.data()+cols*r);
        if(digest(decoded)!=expected(f.id)) {
            printf("DECODE ERROR %s %016llx\n",f.name,(unsigned long long)digest(decoded));
            ++bad;
        }
        if(f.width>1) {
            try {rowBytes(f.id,f.width-1); ++bad;} catch(const std::runtime_error &) {}
        }
        if(f.fast) {
            for(int batch:{1,2,3,4,5,8,11,15,16}) {
                t.rows=batch==11?rows-1:rows;
                Floats x(cols*batch),ref(t.rows*batch),got(ref.size());
                // Per-group maxima force an exact power-of-two activation
                // scale, including zero groups, to isolate kernel error.
                for(size_t i=0;i<x.size();i++) {
                    int q=i%32?int((i*151+i/32*79)%255)-127:127;
                    x[i]=(i/32)%31==0?0.f:std::ldexp(float(q),int(i/32%5)-4);
                }
                scalar.linear(t,x.data(),ref.data(),batch);
                for(Math *m:{&dotOnly,&autoSelect}) {
                    std::fill(got.begin(),got.end(),NAN);
                    auto calls=m->i8mmCalls;
                    m->linear(t,x.data(),got.data(),batch);
                    bool packed=m==&autoSelect && hasDot() && hasI8mm() && t.rows%2==0 && batch>1;
                    check(packed==(m->i8mmCalls>calls),"unexpected kernel");
                    double norm=0,err=0;
                    for(size_t i=0;i<got.size();i++) {
                        double diff=double(ref[i])-got[i];
                        err+=diff*diff;norm+=double(ref[i])*ref[i];
                    }
                    double rel=std::sqrt(err/std::max(norm,1.e-30));
                    if(!(rel<1.e-5)) {
                        printf("PRODUCT ERROR %s %d %s l2 %.6g\n",f.name,batch,kernelName(m->choose(t,batch)),rel);
                        ++bad;
                    }
                    worst=std::max(worst,rel);
                    ++compared;
                }
            }
        }
        ++count;
    }
    for(uint32_t t:{4u,5u,31u,36u,44u,65535u,UINT32_MAX}) {
        try {rowBytes(t,256);++bad;} catch(const std::runtime_error &) {}
    }
    printf("%s types=%d comparisons=%d errors=%d DotProd=%llu I8MM=%llu worst_l2=%.9g\n",
        bad?"FAIL":"PASS",count,compared,bad,
        (unsigned long long)(dotOnly.dotCalls+autoSelect.dotCalls),
        (unsigned long long)autoSelect.i8mmCalls,worst);
    return bad?1:0;
}
