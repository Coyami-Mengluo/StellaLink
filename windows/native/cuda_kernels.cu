// Device only. Clang emits PTX, which the installed NVIDIA driver compiles.
// No CUDA runtime initialization, SDK headers or device libraries are needed.
#define DEV __attribute__((device)) __attribute__((always_inline)) inline
#define KERNEL extern "C" __attribute__((global))
using u8=unsigned char;
using i8=signed char;
using u16=unsigned short;
using u32=unsigned;
using u64=unsigned long long;
enum Format : u32 {
#define STELLA_TYPE(name,id,values,bytes,fast) name=id,
#include "tensor_types.def"
#undef STELLA_TYPE
};

DEV int thread() {int t; asm("mov.u32 %0, %%tid.x;":"=r"(t)); return t;}
DEV int block() {int t; asm("mov.u32 %0, %%ctaid.x;":"=r"(t)); return t;}
DEV int batch() {int t; asm("mov.u32 %0, %%ctaid.y;":"=r"(t)); return t;}
DEV int blocks() {int t; asm("mov.u32 %0, %%nctaid.x;":"=r"(t)); return t;}
DEV int lane() {return thread()&31;}
DEV int warp() {return (block()<<2)+(thread()>>5);} // 128 threads per CTA
DEV int index() {return (block()<<7)+thread();}
DEV float fp(u16 x) {float y; asm("cvt.f32.f16 %0, %1;":"=f"(y):"h"(x));return y;}
DEV u16 half(float x) {u16 y; asm("cvt.rn.f16.f32 %0, %1;":"=h"(y):"f"(x));return y;}
DEV float h(const u8 *p) {return fp(*reinterpret_cast<const u16*>(p));}
DEV float expf32(float x) {float y; asm("ex2.approx.f32 %0, %1;":"=f"(y):"f"(x*1.44269504089f));return y;}
DEV float th(float x) {return 2.f/(1.f+expf32(-2*x))-1.f;}
DEV float rsqrt32(float x) {float y;asm("rsqrt.approx.f32 %0,%1;":"=f"(y):"f"(x));return y;}
DEV float down(float x,int d) {
    float y;asm("shfl.sync.down.b32 %0,%1,%2,31,0xffffffff;":"=f"(y):"f"(x),"r"(d));return y;
}
DEV float first(float x) {
    float y;asm("shfl.sync.idx.b32 %0,%1,0,31,0xffffffff;":"=f"(y):"f"(x));return y;
}
DEV float sum(float x) {
    #pragma unroll
    for(int i=16;i;i>>=1) x+=down(x,i);
    return x;
}
DEV float peak(float x) {
    #pragma unroll
    for(int i=16;i;i>>=1) {float y=down(x,i);x=x>y?x:y;}
    return first(x);
}

#include "cuda_quant.cuh"

// Each warp owns one row. Lanes in the same warp read adjacent values
// from a GGUF block. Keep the original packed bytes resident on the GPU.
DEV float weight(const u8 *p,int col,int type) {
    int j=col&31,group=col>>5;
    switch(type) {
    case F32: return reinterpret_cast<const float*>(p)[col];
    case F16: return h(p+col*2);
    case BF16: return __builtin_bit_cast(float,u32(reinterpret_cast<const u16*>(p)[col])<<16);
    case Q8_0: case Q8_1:
        p+=group*(type==Q8_0?34:36);
        return h(p)*i8(p[(type==Q8_0?2:4)+j]);
    case Q4_0: case Q4_1: case Q5_0: case Q5_1: {
        bool affine=type==Q4_1 || type==Q5_1,extra=type==Q5_0 || type==Q5_1;
        int a=affine?4:2,b=a+(extra?4:0);
        p+=group*(b+16);
        int v=(p[b+(j&15)]>>(j>=16?4:0))&15;
        if(extra) v+=((p[a+(j>>3)]>>(j&7))&1)<<4;
        return affine?h(p)*v+h(p+2):h(p)*(v-(extra?16:8));
    }
    case Q8_K:
        p+=(col>>8)*292;
        return *reinterpret_cast<const float*>(p)*i8(p[4+(col&255)]);
    case Q4_K: case Q5_K: {
        p+=(col>>8)*(type==Q4_K?144:176);
        int g=group&7;
        const u8 *s=p+4;
        int a=g<4?s[g]&63:(s[g+4]&15)+((s[g-4]>>6)<<4);
        int b=g<4?s[g+4]&63:(s[g+4]>>4)+((s[g]>>6)<<4);
        int v=(p[(type==Q4_K?16:48)+(g>>1)*32+j]>>((g&1)*4))&15;
        if(type==Q5_K) v+=((p[16+j]>>g)&1)<<4;
        return h(p)*a*v-h(p+2)*b;
    }
    case Q6_K: {
        p+=(col>>8)*210;
        int b=(col>>7)&1;
        int lo=(p[b*64+(col&63)]>>((col>>6&1)*4))&15;
        int hi=(p[128+b*32+j]>>((group&3)*2))&3;
        return h(p+208)*i8(p[192+((col>>4)&15)])*(lo+hi*16-32);
    }
    default: return otherWeight(p,col,type);
    }
}

KERNEL void embed(const u8 *w,const int *ids,float *x,int cols,int stride,int type,float scale) {
    int col=index(),s=batch();
    if(col>=cols) return;
    auto row=w+u64(ids[s])*stride;
    float v=type==Q8_0 && cols%128==0?h(row+cols+2*(col>>5))*i8(row[col]):weight(row,col,type);
    x[u64(s)*cols+col]=scale*v;
}

using Vec= float __attribute__((ext_vector_type(4)));
// CUDA Q8_0 rows store all 32-value blocks first and the original fp16
// scales immediately afterwards. A warp can then read 128 bytes at once.
template<int tile>
DEV void q8mat(const u8 *p,const float *input,float *out,const float *bias,int row,
               int base,int rows,int cols,int n) {
    float acc[tile]={};
    for(int i=4*lane();i<cols;i+=128) {
        u32 v=*reinterpret_cast<const u32*>(p+i);
        Vec w=Vec{float(i8(v)),float(i8(v>>8)),float(i8(v>>16)),float(i8(v>>24))}*h(p+cols+2*(i>>5));
        #pragma unroll
        for(int k=0;k<tile;k++) if(tile==1 || base+k<n) {
            auto a=*reinterpret_cast<const Vec*>(input+u64(base+k)*cols+i);
            acc[k]+=a.x*w.x+a.y*w.y+a.z*w.z+a.w*w.w;
        }
    }
    #pragma unroll
    for(int k=0;k<tile;k++) if(tile==1 || base+k<n) {
        float f=sum(acc[k]);
        if(!lane()) out[u64(base+k)*rows+row]=bias?f+bias[row]:f;
    }
}
template<int tile,bool q8,int fixed=-1>
DEV void mat(const u8 *w,const float *input,float *out,const float *bias,const int *expert,
             int rows,int cols,int stride,int type,int n) {
    int row=warp(),base=batch()*tile;
    if(row>=rows) return;
    u64 at=row;
    // A resident bank is indexed by expert id. For a streamed bank each
    // job points to its selected plane (hot slot or temporary upload).
    if(!w) w=reinterpret_cast<const u8 *const *>(expert)[base];
    else if(expert) at+=u64(expert[base])*rows;
    const u8 *p=w+at*stride;
    if constexpr(q8) return q8mat<tile>(p,input,out,bias,row,base,rows,cols,n);
    float acc[tile]={};
    if constexpr(fixed==Q4_K || fixed==Q6_K) {
        // One warp visits all eight groups of each K block. Constant group
        // offsets let the compiler reuse the header and scale loads. Keep
        // the lane assignment and FP32 accumulation order of the generic path.
        for(int start=0;start<cols;start+=256) {
            auto block=p+(start>>8)*(fixed==Q4_K?144:210);
            #pragma unroll
            for(int g=0;g<8;g++) {
                int j=32*g+lane();
                float v=weight(block,j,fixed);
                #pragma unroll
                for(int k=0;k<tile;k++) if(tile==1 || base+k<n)
                    acc[k]+=v*input[u64(base+k)*cols+start+j];
            }
        }
    } else for(int i=lane();i<cols;i+=32) {
        float v=weight(p,i,type);
        #pragma unroll
        for(int k=0;k<tile;k++) if(tile==1 || base+k<n) acc[k]+=v*input[u64(base+k)*cols+i];
    }
    #pragma unroll
    for(int k=0;k<tile;k++) if(tile==1 || base+k<n) {
        float f=sum(acc[k]);
        if(!lane()) out[u64(base+k)*rows+row]=bias?f+bias[row]:f;
    }
}
#define MATRIX(name,tile,q8,kind) \
    KERNEL void name(const u8 *w,const float *input,float *out,const float *bias,const int *expert, \
                     int rows,int cols,int stride,int type,int n) { \
        mat<tile,q8,kind>(w,input,out,bias,expert,rows,cols,stride,type,n); \
    }
MATRIX(mat1,1,false,-1)
MATRIX(mat4,4,false,-1)
MATRIX(q8_1row,1,true,-1)
MATRIX(q8_4row,4,true,-1)
MATRIX(q8_8row,8,true,-1)
MATRIX(q4k_1row,1,false,Q4_K)
MATRIX(q4k_4row,4,false,Q4_K)
MATRIX(q6k_1row,1,false,Q6_K)
MATRIX(q6k_4row,4,false,Q6_K)

DEV u32 pair16(float x,float y) {return u32(half(x))|(u32(half(y))<<16);}
// Tensor Core prefill. Each block computes 16 input rows by eight output
// channels. Four warps own disjoint K slices and reduce their FP32 results.
KERNEL void q8_prefill(const u8 *w,const float *input,float *out,const float *bias,
                        int rows,int cols,int stride,int n) {
    __attribute__((shared)) float partial[512];
    int tid=thread(),part=tid>>5,g=lane()>>2,pair=(lane()&3)*2;
    int row=block()*8+g;
    const u8 *p=w+u64(row)*stride;
    float d0=0,d1=0,d2=0,d3=0;
    for(int base=part*32;base<cols;base+=128) {
        float scale=h(p+cols+base/16);
        #pragma unroll
        for(int step=0;step<32;step+=8) {
            int i=base+step+pair;
            u16 bits=*reinterpret_cast<const u16*>(p+i);
            auto b=pair16(scale*i8(bits),scale*i8(bits>>8));
            auto a=input+g*cols+i;
            auto a0=g<n?pair16(a[0],a[1]):0u;
            auto a1=g+8<n?pair16(a[8*cols],a[8*cols+1]):0u;
            asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                :"+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3):"r"(a0),"r"(a1),"r"(b));
        }
    }
    float *scratch=partial+128*part+8*g+pair;
    scratch[0]=d0;scratch[1]=d1;scratch[64]=d2;scratch[65]=d3;
    asm volatile("bar.sync 0;":::"memory");
    int s=tid>>3,j=block()*8+(tid&7);
    if(s<n) {
        float f=(partial[tid]+partial[tid+128])+(partial[tid+256]+partial[tid+384]);
        out[s*rows+j]=bias?f+bias[j]:f;
    }
}

DEV void norm(const float *src,const float *scale,float *dst,int width,float eps) {
    float ss=0;
    for(int i=lane();i<width;i+=32) ss+=src[i]*src[i];
    float f=rsqrt32(first(sum(ss))/width+eps);
    for(int i=lane();i<width;i+=32) dst[i]=src[i]*f*scale[i];
}
KERNEL void rms(const float *src,const float *scale,float *dst,int width,float eps,int n) {
    int s=warp();
    if(s<n) norm(src+s*width,scale,dst+s*width,width,eps);
}
KERNEL void add(float *x,const float *a,int size) {
    int i=index();if(i<size) x[i]+=a[i];
}
KERNEL void glu(float *gate,const float *up,int size,int gelu) {
    int i=index();
    if(i<size) {
        float v=gate[i];
        gate[i]=up[i]*(gelu?.5f*v*(1+th(.7978845608f*v*(1+.044715f*v*v))):v/(1+expf32(-v)));
    }
}
KERNEL void cap(float *x,int size,float limit) {
    int i=index();if(i<size) x[i]=limit*th(x[i]/limit);
}

// One warp per token, with the same ascending expert-id tie break as CPU.
// A routed job stores only its selected id and normalized contribution.
KERNEL void route(float *logits,int *ids,float *weights,int experts,int used,int renorm,int count) {
    int s=warp();
    if(s>=count) return;
    logits+=s*experts;
    ids+=s*used;
    weights+=s*used;
    float top=-3.40282346e38f;
    float bad=0;
    for(int i=lane();i<experts;i+=32) {
        float f=logits[i];
        if((__builtin_bit_cast(u32,f)&0x7f800000u)==0x7f800000u) bad=1;
        top=top>f?top:f;
    }
    top=peak(top);
    bad=first(sum(bad));
    float den=0;
    if(!renorm) {
        for(int i=lane();i<experts;i+=32) den+=expf32(logits[i]-top);
        den=first(sum(den));
    }
    for(int k=0;k<used;k++) {
        float value=-__builtin_inff();
        int chosen=experts;
        for(int i=lane();i<experts;i+=32) if(logits[i]>value) {value=logits[i];chosen=i;}
        value=peak(value);
        int id=-int(peak(chosen<experts && logits[chosen]==value?-float(chosen):-float(experts)));
        if(id>=experts) {bad=1;id=0;}
        float f=expf32(value-top);
        if(!lane()) {
            ids[k]=id;
            weights[k]=f;
            logits[id]=-__builtin_inff();
        }
        if(renorm) den+=f;
        asm volatile("bar.warp.sync 0xffffffff;":::"memory");
    }
    if(lane()<used) weights[lane()]=bad?__builtin_bit_cast(float,0x7fc00000u):weights[lane()]/den;
}
KERNEL void expandRows(const float *in,float *out,int dim,int used) {
    int i=index(),s=batch();
    if(i<dim) out[s*dim+i]=in[(s/used)*dim+i];
}
KERNEL void mixExperts(const float *rows,const float *weights,const float *shared,float *out,int dim,int used) {
    int i=index(),s=batch();
    if(i>=dim) return;
    float f=shared?out[s*dim+i]/(1+expf32(-shared[s])):0.f;
    for(int k=s*used;k<(s+1)*used;k++) f+=rows[k*dim+i]*weights[k];
    out[s*dim+i]=f;
}

// One warp per head. Synchronize within the warp before reading a
// different lane's normalized value for interleaved rotations.
KERNEL void rotary(float *q,float *k,const float *v,u16 *keys,u16 *values,const float *qn,
                   const float *kn,const float *angles,int heads,int kvHeads,int width,int rot,
                   int interleaved,float eps,const int *position) {
    int t=warp(),s=batch();
    if(t>=heads+kvHeads) return;
    bool query=t<heads;
    int id=query?t:t-heads;
    int off=(s*(query?heads:kvHeads)+id)*width;
    auto src=(query?q:k)+off;
    auto scale=query?qn:kn;
    if(scale) {
        norm(src,scale,src,width,eps);
        asm volatile("bar.warp.sync 0xffffffff;":::"memory");
    }
    auto cs=angles+s*rot;
    int halfRot=rot>>1;
    for(int j=lane();j<halfRot;j+=32) {
        int a=interleaved?2*j:j,b=interleaved?a+1:j+halfRot;
        float x=src[a],y=src[b];
        src[a]=x*cs[j]-y*cs[j+halfRot];
        src[b]=y*cs[j]+x*cs[j+halfRot];
    }
    if(!query) {
        asm volatile("bar.warp.sync 0xffffffff;":::"memory");
        u64 base=(u64(*position+s)*kvHeads+id)*width;
        for(int j=lane();j<width;j+=32) {
            keys[base+j]=half(src[j]);
            values[base+j]=half(v[off+j]);
        }
    }
}

KERNEL void scores(const float *q,const u16 *keys,float *p,int heads,int kvHeads,int width,
                   const int *position,int stride,int window,float scale,float limit) {
    int id=batch(),s=id/heads,h=id%heads;
    int end=*position+s+1,start=window && end>window?end-window:0;
    auto query=q+id*width;
    for(int t=start+warp();t<end;t+=4*blocks()) {
        auto key=keys+(u64(t)*kvHeads+h/(heads/kvHeads))*width;
        float x=0;
        for(int i=lane();i<width;i+=32) x+=query[i]*fp(key[i]);
        x=sum(x)*scale;
        if(!lane()) p[u64(id)*stride+t-start]=limit?limit*th(x/limit):x;
    }
}
KERNEL void probabilities(float *p,int heads,const int *position,int stride,int window,int count) {
    int id=warp();
    if(id>=count) return;
    int n=*position+id/heads+1;
    if(window && n>window) n=window;
    p+=u64(id)*stride;
    float top=-3.40282346e38f;
    for(int i=lane();i<n;i+=32) top=top>p[i]?top:p[i];
    top=peak(top);
    float den=0;
    for(int i=lane();i<n;i+=32) {float f=expf32(p[i]-top);den+=f;p[i]=f;}
    float inv=1.f/first(sum(den));
    for(int i=lane();i<n;i+=32) p[i]*=inv;
}
KERNEL void weighted(const float *p,const u16 *values,float *out,int heads,int kvHeads,
                     int width,const int *position,int stride,int window) {
    int id=batch(),s=id/heads,h=id%heads,i=index();
    if(i>=width) return;
    int end=*position+s+1,start=window && end>window?end-window:0,step=kvHeads*width;
    auto src=values+(u64(start)*kvHeads+h/(heads/kvHeads))*width+i;
    p+=u64(id)*stride;
    float v=0;
    int j=0;
    for(;j+7<end-start;j+=8) {
        #pragma unroll
        for(int k=0;k<8;k++) v+=fp(src[u64(j+k)*step])*p[j+k];
    }
    for(;j<end-start;j++) v+=fp(src[u64(j)*step])*p[j];
    out[id*width+i]=v;
}
