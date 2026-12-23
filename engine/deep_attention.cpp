#include "deep.h"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <cstring>
#include <numeric>
#include <limits>

namespace stella::deep {
namespace {
struct Rotation {
    float cs[32],sn[32];
    explicit Rotation(int pos,bool yarn) {
        const float theta=yarn?160000.f:10000.f;
        auto correction=[&](float turns) {
            return 32.f*std::log(65536.f/(2*std::numbers::pi_v<float>*turns))/std::log(theta);
        };
        float lo=std::floor(correction(32)),hi=std::ceil(correction(1));
        for(int j=0;j<32;j++) {
            float ramp=yarn?std::clamp((j-lo)/(hi-lo),0.f,1.f):0.f;
            float angle=pos*std::pow(theta,-float(j)/32)*(1.f-ramp+ramp/16);
            sn[j]=std::sin(angle); cs[j]=std::cos(angle);
        }
    }
    void apply(float *x,bool inverse=false,int width=Head) const {
        x+=width-64;
        for(int j=0;j<32;j++,x+=2) {
            float a=x[0],b=x[1],s=inverse?-sn[j]:sn[j];
            x[0]=a*cs[j]-b*s;
            x[1]=a*s+b*cs[j];
        }
    }
};
// E2M1 with a power-of-two group scale. Midpoints round to even.
void indexQuant(float *a) {
    static constexpr float levels[]={0,.5f,1,1.5f,2,3,4,6};
    for(int pos=0;pos<IndexDim;pos+=32) {
        float peak=0;
        for(int j=0;j<32;j++) peak=std::max(peak,std::abs(a[pos+j]));
        if(peak==0) continue;
        float s=std::exp2(std::ceil(std::log2(std::max(peak/6.f,0x1p-126f))));
        for(int j=0;j<32;j++) {
            float &v=a[pos+j],z=std::abs(v)/s;
            int k=0;
            while(k<7) {
                const float mid=.5f*(levels[k]+levels[k+1]);
                if(z<mid || (z==mid && !(k&1))) break;
                ++k;
            }
            v=std::copysign(levels[k]*s,v);
        }
    }
}
size_t dataOffset(int capacity,int source) {
    size_t before=source==2?0:source==8?1:source==14?2:3;
    return before*(capacity/2)*(Head+IndexDim)*sizeof(float);
}
// Resolve sorted adjacent rows in one read. RAM and UFS use identical indexes.
template<int Width>
void gather(const KvStore &store,size_t offset,const int *ids,int count,float *out) {
    int i=0;
    while(i<count) {
        int next=i+1;
        while(next<count && ids[next]==ids[next-1]+1) ++next;
        store.get(offset+size_t(ids[i])*Width*sizeof(float),out+i*Width,
                  size_t(next-i)*Width*sizeof(float));
        i=next;
    }
}
void top(std::vector<int> &ids,const Floats &scores,int count) {
    if(int(ids.size())<=count) return;
    std::nth_element(ids.begin(),ids.begin()+count,ids.end(),[&](int a,int b) {
        return scores[a]==scores[b]?a<b:scores[a]>scores[b];
    });
    ids.resize(count);
    std::sort(ids.begin(),ids.end());
}
}
void Runner::indexPositions(int index,const float *x,const float *qr,int pos,int batch) {
    const auto &b=w.layers[index];
    const size_t base=dataOffset(capacity,b.source);
    const size_t keyBase=base+size_t(capacity/b.ratio)*Head*sizeof(float);
    Floats queries,weights;
    if((pos+batch)/b.ratio>TopK) {
        queries.resize(batch*IndexHeads*IndexDim);
        weights.resize(batch*IndexHeads);
        math.linear(b.indexQ,qr,queries.data(),batch);
        math.linear(b.indexProj,x,weights.data(),batch);
    }
    for(int s=0;s<batch;s++) {
        checkpoint();
        auto &result=selection[s];
        auto &ids=result.ids;
        const int p=pos+s,visible=(p+1)/b.ratio;
        if(index==20) result.candidates.clear();
        if(index>20 && !result.candidates.empty()) ids=result.candidates;
        else {ids.resize(visible);std::iota(ids.begin(),ids.end(),0);}
        if(visible>TopK) {
            float *query=queries.data()+s*IndexHeads*IndexDim;
            Rotation rotation(p,true);
            for(int h=0;h<IndexHeads;h++) {
                auto q=query+h*IndexDim;
                rotation.apply(q,false,IndexDim);
                indexQuant(q);
            }
            Floats scores(visible,-std::numeric_limits<float>::infinity());
            constexpr int tile=1024;
            Floats keys(tile*IndexDim);
            for(int start=0;start<int(ids.size());start+=tile) {
                checkpoint();
                int n=std::min(tile,int(ids.size())-start);
                gather<IndexDim>(kv,keyBase,ids.data()+start,n,keys.data());
                math.pool.parallel(n,[&](int lo,int hi) {
                    for(int i=lo;i<hi;i++) {
                        float score=0;
                        auto key=keys.data()+i*IndexDim;
                        for(int h=0;h<IndexHeads;h++) {
                            float logit=dot(query+h*IndexDim,key,IndexDim);
                            score+=std::max(0.f,logit)*weights[s*IndexHeads+h];
                        }
                        scores[ids[start+i]]=score/64.f;
                    }
                });
            }
            // Layer 20 selects blocks for the next four indexers. Its own TopK
            // still uses all visible positions, with no block mask applied.
            if(index==20 && visible>CandidateBlocks*CandidateSize) {
                int blocks=(visible+CandidateSize-1)/CandidateSize;
                Floats maxima(blocks,-std::numeric_limits<float>::infinity());
                for(int i=0;i<visible;i++) maxima[i/CandidateSize]=std::max(maxima[i/CandidateSize],scores[i]);
                maxima.back()=std::numeric_limits<float>::infinity();
                std::vector<int> chosen(blocks);
                std::iota(chosen.begin(),chosen.end(),0);
                top(chosen,maxima,CandidateBlocks);
                for(int id:chosen) for(int j=id*CandidateSize;j<std::min(visible,(id+1)*CandidateSize);j++)
                    result.candidates.push_back(j);
            }
            top(ids,scores,TopK);
        }
        result.rows.resize(ids.size()*Head);
        gather<Head>(kv,base,ids.data(),int(ids.size()),result.rows.data());
    }
}
void Runner::attention(int index,const float *x,float *y,int pos,int batch) {
    auto &b=w.layers[index];
    auto &mem=memory[index];
    auto &kv=mem.window;
    const int keep=std::min(Window-1,pos);
    check(int(kv.size())>=keep*Head,"DeepSeek 滑窗缓存不完整");
    if(keep) std::memmove(kv.data(),kv.data()+kv.size()-keep*Head,keep*Head*sizeof(float));
    kv.resize((keep+batch)*Head);
    auto current=kv.data()+keep*Head;
    Floats qr(batch*1280),q(batch*Heads*Head);
    math.linear(b.qA,x,qr.data(),batch);
    for(int j=0;j<batch;j++) {
        float *v=qr.data()+j*1280;
        rms(v,b.qNorm.fp(),v,1280,Eps);
    }
    math.linear(b.qB,qr.data(),q.data(),batch);
    math.linear(b.kv,x,current,batch);
    checkpoint();
    if(b.source==index) {
        const int carry=pos%b.ratio,complete=(batch+carry)/b.ratio;
        Floats raw((batch+carry)*Head),gate(raw.size());
        if(carry) {
            check(mem.raw.size()==Head && mem.gate.size()==Head,"压缩位置不完整");
            std::copy_n(mem.raw.data(),Head,raw.data());
            std::copy_n(mem.gate.data(),Head,gate.data());
        }
        math.linear(b.compress,x,raw.data()+carry*Head,batch);
        if(b.ratio==2) math.linear(b.compressGate,x,gate.data()+carry*Head,batch);
        if((batch+carry)%b.ratio) {
            mem.raw.assign(raw.end()-Head,raw.end());
            mem.gate.assign(gate.end()-Head,gate.end());
        }
        Floats latent(complete*Head);
        for(int j=0;j<complete;j++) {
            auto src=raw.data()+j*b.ratio*Head;
            auto dst=latent.data()+j*Head;
            if(b.ratio==1) std::copy_n(src,Head,dst);
            else {
                auto g=gate.data()+j*2*Head;
                for(int d=0;d<Head;d++) {
                    float first=1.f/(1.f+std::exp(g[d+Head]-g[d]));
                    dst[d]=first*src[d]+(1-first)*src[d+Head];
                }
            }
            rms(dst,b.compressNorm.fp(),dst,Head,Eps);
        }
        int start=pos/b.ratio;
        const size_t base=dataOffset(capacity,index);
        if(complete && capacity/b.ratio>TopK) {
            // Keys use the compressor output before applying RoPE to the KV rows.
            Floats indexKeys(complete*IndexDim);
            math.linear(b.indexK,latent.data(),indexKeys.data(),complete);
            for(int j=0;j<complete;j++) {
                auto key=indexKeys.data()+j*IndexDim;
                rms(key,b.indexKnorm.fp(),key,IndexDim,Eps);
                Rotation((start+j)*b.ratio,true).apply(key,false,IndexDim);
                indexQuant(key);
            }
            size_t keyBase=base+size_t(capacity/b.ratio)*Head*sizeof(float);
            this->kv.put(keyBase+size_t(start)*IndexDim*sizeof(float),indexKeys.data(),indexKeys.size()*sizeof(float));
        }
        for(int j=0;j<complete;j++) Rotation((start+j)*b.ratio,true).apply(latent.data()+j*Head);
        if(complete) this->kv.put(base+size_t(start)*Head*sizeof(float),latent.data(),latent.size()*sizeof(float));
    }
    if(b.indexQ.rows) indexPositions(index,x,qr.data(),pos,batch);
    for(int j=0;j<batch;j++) {
        int p=pos+j;
        Rotation rot(p,b.ratio!=0);
        auto v=current+j*Head;
        rms(v,b.kvNorm.fp(),v,Head,Eps);
        rot.apply(v);
        int regular=std::min(p+1,Window);
        int extra=b.ratio?int(selection[j].ids.size()):0;
        auto window=kv.data()+(keep+j+1-regular)*Head;
        auto compressed=extra?selection[j].rows.data():nullptr;
        int count=regular+extra;
        math.pool.parallel(Heads,[&](int begin,int end){
            auto key=[&](int idx) {return idx<regular?window+idx*Head:compressed+(idx-regular)*Head;};
            float weights[Window+TopK];
            for(int h=begin;h<end;h++) {
                auto row=q.data()+(j*Heads+h)*Head;
                rot.apply(row);
                float sink=b.sinks.fp()[h],peak=sink;
                for(int k=0;k<count;k++) {
                    weights[k]=dot(row,key(k),Head)/std::sqrt(float(Head));
                    peak=std::max(peak,weights[k]);
                }
                float sum=std::exp(sink-peak);
                for(int k=0;k<count;k++) {weights[k]=std::exp(weights[k]-peak);sum+=weights[k];}
                std::fill_n(row,Head,0);
                for(int k=0;k<count;k++) {
                    auto val=key(k);
                    float a=weights[k]/sum;
                    for(int d=0;d<Head;d++) row[d]+=a*val[d];
                }
                rot.apply(row,true);
            }
        });
    }
    Floats a(batch*8192),part(batch*Group),projected(batch*1024);
    for(int g=0;g<8;g++) {
        Tensor slice=b.oA;
        slice.data+=slice.stride*1024*g;
        slice.rows=1024;
        for(int j=0;j<batch;j++) std::copy_n(q.data()+(j*8+g)*Group,Group,part.data()+j*Group);
        math.linear(slice,part.data(),projected.data(),batch);
        for(int j=0;j<batch;j++) std::copy_n(projected.data()+j*1024,1024,a.data()+j*8192+g*1024);
    }
    math.linear(b.oB,a.data(),y,batch);
}
}
