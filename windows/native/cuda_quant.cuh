// Slow-path formats share the GPU tables with the Android Vulkan kernels.
// Offsets are in 32-bit words, values are indexed a byte at a time.
#include "dense_lut.h"
extern "C" {
__attribute__((device)) u8 stella_iq[STELLA_TABLES_END*4];
}
DEV int lut(int bank,int offset) {return stella_iq[bank*4+offset];}
DEV int nibble(const u8 *a,int i) {return (a[i>>1]>>(4*(i&1)))&15;}
DEV u32 little16(const u8 *p) {return u32(p[0])|(u32(p[1])<<8);}
DEV u32 little32(const u8 *p) {return little16(p)|(little16(p+2)<<16);}
DEV float magnitude(u8 x) {
    int e=(x>>3)&15,m=x&7;
    return e?float(8+m)*__builtin_bit_cast(float,u32(e+117)<<23):float(m)/512;
}

DEV float otherWeight(const u8 *p,int col,int type) {
    int j=col&31,group=(col>>5)&7,idx=col&255;
    switch(type) {
    case I8:return i8(p[col]);
    case I16:return reinterpret_cast<const short*>(p)[col];
    case I32:return reinterpret_cast<const int*>(p)[col];
    case I64:return reinterpret_cast<const long long*>(p)[col];
    case F64:return float(reinterpret_cast<const double*>(p)[col]);
    case F8_E4M3: {
        auto b=p[col];
        return (b&127)==127?__builtin_bit_cast(float,0x7fc00000u):(b&128?-1:1)*magnitude(b);
    }
    case Q1_0: case Q2_0: {
        int bits=type==Q1_0?1:2;
        p+=(col*bits>>7)*18;
        int v=p[2+((col*bits>>3)&15)]>>((col*bits)&7);
        return h(p)*(bits==1?2*(v&1)-1:(v&3)-1);
    }
    case TQ1_0: case PTQ1_0: {
        int tail=type==TQ1_0?4:2;
        p+=col/(64*tail)*(13*tail+2);
        int off=col%(64*tail),w=8*tail,start=0;
        if(off>=40*tail) {start=w;off-=40*tail;w=4*tail;}
        if(off>=20*tail && start) {start+=w;off-=20*tail;w=tail;}
        int d=off/w;
        int m=d==0?1:d==1?3:d==2?9:d==3?27:81;
        return h(p+13*tail)*((u8(p[start+(off%w)]*m)*3>>8)-1);
    }
    case Q2_K: case Q3_K: case TQ2_0: {
        bool two=type==Q2_K,three=type==Q3_K;
        p+=(col>>8)*(two?84:three?110:66);
        int block=idx>>4;
        int v=(p[(two?16:three?32:0)+(idx>>7)*32+j]>>((group&3)*2))&3;
        if(two) return h(p+80)*(p[block]&15)*v-h(p+82)*(p[block]>>4);
        if(!three) return h(p+64)*(v-1);
        int lo=(p[96+(block&7)]>>((block>>3)*4))&15;
        int hi=(p[104+(block&3)]>>((block>>2)*2))&3;
        if(!(p[j]&(1<<group))) v-=4;
        return h(p+108)*(lo+16*hi-32)*v;
    }
    case MXFP4: case IQ4_NL: {
        bool fp4=type==MXFP4;
        p+=(col>>5)*(fp4?17:18);
        float scale=fp4?(p[0]<2?(p[0]?0x1p-127f:0x1p-128f):__builtin_bit_cast(float,(u32(p[0])-1)<<23)):h(p);
        int q=(p[(fp4?1:2)+(j&15)]>>((j>>4)*4))&15;
        return scale*i8(lut(fp4?STELLA_FP4:STELLA_NL,q));
    }
    case NVFP4: {
        p+=(col>>6)*36;
        int g=(col>>4)&3;
        float d=p[g]==127?0:magnitude(p[g])*.5f;
        int code=(p[4+g*8+(j&7)]>>((j&8)?4:0))&15;
        return d*i8(lut(STELLA_FP4,code));
    }
    case IQ4_XS: {
        p+=(col>>8)*136;
        int q=(p[8+16*group+(j&15)]>>((j>>4)*4))&15;
        int scale=nibble(p+4,group)+16*((little16(p+2)>>(2*group))&3)-32;
        return h(p)*scale*i8(lut(STELLA_NL,q));
    }
    case IQ1_S: case IQ1_M: {
        int k=idx>>3,flags,scale,low;
        float d;
        if(type==IQ1_S) {
            p+=(col>>8)*50;
            int meta=little16(p+34+2*group);
            scale=(meta>>12)&7;
            flags=((meta>>(3*(k&3)))&7)|((meta>>12)&8);
            d=h(p);low=p[2+k];
        } else {
            p+=(col>>8)*56;
            u16 raw=(p[49]>>4)|(p[51]&240)|((p[53]&240)<<4)|((p[55]&240)<<8);
            d=fp(raw);low=p[k];
            flags=nibble(p+32,k);
            scale=(little16(p+48+2*(k>>3))>>(3*((k>>1)&3)))&7;
        }
        int elem=i8(lut(STELLA_IQ1S,(low+256*(flags&7))*8+(j&7)));
        return d*(scale*2+1)*(elem+((flags&8)?-.125f:.125f));
    }
    case IQ2_XXS: case IQ2_XS: case IQ2_S: case IQ3_XXS: case IQ3_S: {
        p+=(col>>8)*(type==IQ2_XXS?66:type==IQ2_XS?74:type==IQ2_S?82:type==IQ3_XXS?98:110);
        int signs,value,k=idx>>3,jj=j>>3;
        float scale=h(p);
        if(type==IQ2_XXS || type==IQ3_XXS) {
            bool two=type==IQ2_XXS;
            u32 bits=little32(p+(two?6+8*group:66+4*group));
            signs=lut(STELLA_SIGNS,(bits>>(7*jj))&127);
            scale*=(2*(bits>>28)+1)*(two?.125f:.25f);
            value=two?lut(STELLA_IQ2XXS,8*p[2+8*group+jj]+(j&7)):
                      lut(STELLA_IQ3XXS,4*p[2+(idx>>2)]+(j&3));
        } else if(type==IQ2_XS) {
            int bits=little16(p+2+2*k);
            signs=lut(STELLA_SIGNS,bits>>9);
            value=lut(STELLA_IQ2XS,(bits&511)*8+(j&7));
            scale*=(2*nibble(p+66,k>>1)+1)*.125f;
        } else if(type==IQ2_S) {
            signs=p[34+k];
            int code=p[2+k]+256*((p[66+group]>>(2*jj))&3);
            value=lut(STELLA_IQ2S,code*8+(j&7));
            scale*=(2*nibble(p+74,k>>1)+1)*.125f;
        } else {
            signs=p[74+k];
            int code=p[2+(idx>>2)]+256*((p[66+group]>>(j>>2))&1);
            value=lut(STELLA_IQ3S,code*4+(j&3));
            scale*=2*nibble(p+106,group)+1;
        }
        return scale*value*((signs>>(j&7))&1?-1:1);
    }
    default:return __builtin_bit_cast(float,0x7fc00000u);
    }
}
