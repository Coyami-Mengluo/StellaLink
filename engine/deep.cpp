#include "deep.h"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace stella::deep {
namespace {
float sigmoid(float f) {return 1.f/(1.f+std::exp(-f));}
float invRms(const float *p,int n) {return 1.f/std::sqrt(dot(p,p,n)/n+Eps);}
Route select(float *scores,const float *bias) {
    std::array<int,N> order;
    std::iota(order.begin(),order.end(),0);
    for(int i=0;i<N;i++) {
        float v=scores[i];
        scores[i]=std::sqrt(std::max(0.f,v)+std::log1p(std::exp(-std::abs(v))));
        check(std::isfinite(scores[i]) && std::isfinite(bias[i]),"专家路由出现非有限值");
    }
    std::partial_sort(order.begin(),order.begin()+K,order.end(),[&](int i,int j) {
        float a=scores[i]+bias[i],b=scores[j]+bias[j];
        return a==b?i<j:a>b;
    });
    Route result;
    float sum=1e-20f;
    for(int i=0;i<K;i++) {
        result.ids[i]=order[i];
        result.weights[i]=scores[order[i]];
        sum+=result.weights[i];
    }
    for(auto &v:result.weights) v*=1.5f/sum;
    return result;
}
}
void Runner::embed(State &s,int id) {
    check(id>=0 && id<V,"词元超出 DeepSeek 词表");
    auto t=w.embedding.tensor;
    std::vector<byte> row(t.stride);
    w.embedding.readAt(t.stride*id,t.stride,row.data());
    t.data=row.data(); t.rows=1;
    unpack(t,0,s.h.data());
    for(int i=1;i<H;i++) std::copy_n(s.h.data(),D,s.h.data()+i*D);
    s.pre={1,0,0,0};
    s.token=id;
}
Mix Runner::connect(const State &s,const Connection &weights) {
    Mix mix;
    float values[24];
    const float *base=weights.base.fp(),*scale=weights.scale.fp();
    float factor=invRms(s.h.data(),StreamSize);
    math.linear(weights.fn,s.h.data(),values,1);
    for(int i=0;i<H;i++) {
        mix.pre[i]=sigmoid(values[i]*factor*scale[0]+base[i])+HcEps;
        mix.post[i]=2*sigmoid(values[H+i]*factor*scale[1]+base[H+i]);
        auto &row=mix.comb[i];
        for(int j=0;j<H;j++) {
            int k=2*H+i*H+j;
            row[j]=values[k]*factor*scale[2]+base[k];
        }
        float peak=*std::max_element(row,row+H);
        float sum=0;
        for(auto &v:row) {v=std::exp(v-peak);sum+=v;}
        for(auto &v:row) v=v/sum+HcEps;
    }
    // The first row normalization is the softmax above.
    for(int round=0;round<20;round++) {
        if(round) for(auto &row:mix.comb) {
            float total=HcEps;
            for(auto v:row) total+=v;
            for(auto &v:row) v/=total;
        }
        for(int j=0;j<H;j++) {
            float total=HcEps;
            for(auto &row:mix.comb) total+=row[j];
            for(auto &row:mix.comb) row[j]/=total;
        }
    }
    return mix;
}
void Runner::collapse(const State &s,const Tensor &norm,float *out) {
    std::fill_n(out,D,0);
    for(int i=0;i<H;i++) {
        const float *v=s.h.data()+i*D;
        for(int d=0;d<D;d++) out[d]+=s.pre[i]*v[d];
    }
    rms(out,norm.fp(),out,D,Eps);
}
void Runner::combine(State &s,const Mix &mix,const float *y) {
    Floats next(StreamSize);
    for(int j=0;j<H;j++) {
        auto dst=next.data()+j*D;
        for(int d=0;d<D;d++) dst[d]=mix.post[j]*y[d];
        for(int i=0;i<H;i++) {
            auto src=s.h.data()+i*D;
            for(int d=0;d<D;d++) dst[d]+=mix.comb[i][j]*src[d];
        }
    }
    s.h.swap(next);
    s.pre=mix.pre;
}
void Runner::experts(int index,std::span<State> xs,const float *x,float *y) {
    auto &b=w.layers[index];
    int n=int(xs.size());
    Floats routes(N*n);
    math.linear(b.router,x,routes.data(),n);
    struct Assignment { int token; float weight; };
    std::array<std::vector<Assignment>,N> groups;
    std::vector<int> active;
    for(int i=0;i<n;i++) {
        auto &r=xs[i].route;
        r=select(routes.data()+i*N,b.bias.fp());
        for(int j=0;j<K;j++) groups[r.ids[j]].push_back({i,r.weights[j]});
    }
    for(int i=0;i<N;i++) if(!groups[i].empty()) active.push_back(i);
    // At most six outstanding slices even for a 16-token prefill.
    cache.prepare(index,active);
    std::deque<ExpertCache::Ticket> queue;
    size_t issued=0;
    auto fill=[&] {
        while(queue.size()<K && issued<active.size())
            queue.push_back(cache.request(index,active[issued++],stats));
    };
    fill();
    Floats gate(M*n),up(M*n),inputs(D*n),outputs(D*n);
    auto run=[&](Tensor a,Tensor u,Tensor d,const float *src,float *dst,
                 float limit,std::span<const Assignment> assignments) {
        int count=assignments.empty()?n:int(assignments.size());
        math.linear(a,src,gate.data(),count);
        math.linear(u,src,up.data(),count);
        for(int i=0;i<count;i++) {
            float scale=assignments.empty()?1.f:assignments[i].weight;
            for(int j=i*M;j<(i+1)*M;j++) {
                float g=gate[j],v=up[j];
                if(limit>0) { g=std::min(g,limit);v=std::clamp(v,-limit,limit); }
                gate[j]=scale*g*sigmoid(g)*v;
            }
        }
        math.linear(d,gate.data(),dst,count);
    };
    run(b.gate,b.up,b.down,x,y,b.sharedClamp,{});
    for(int id:active) {
        checkpoint();
        auto slice=cache.get(index,queue.front());
        queue.pop_front();
        fill();
        auto &group=groups[id];
        for(size_t j=0;j<group.size();j++) std::copy_n(x+group[j].token*D,D,inputs.data()+j*D);
        run(slice->gate,slice->up,slice->down,inputs.data(),outputs.data(),b.clamp,group);
        for(size_t j=0;j<group.size();j++) {
            auto out=y+group[j].token*D, val=outputs.data()+j*D;
            for(int d=0;d<D;d++) out[d]+=val[d];
        }
    }
    stats.cacheBytes=cache.allocated;
}
void Runner::block(int index,std::span<State> xs,int pos) {
    checkpoint();
    int n=int(xs.size());
    check(index>=0 && size_t(index)<w.layers.size() && n>=1 && n<=16 &&
          pos>=0 && pos<=capacity-n,"DeepSeek 文本上下文超出限制");
    auto &layer=w.layers[index];
    struct Drop {
        const Block &block;
        ~Drop(){block.release();}
    } drop{layer};
    if(layer.engram>=0) engram(layer,xs,pos);
    Floats x(D*n),y(D*n);
    std::vector<Mix> mixes(n);
    for(int pass=0;pass<2;pass++) {
        for(int j=0;j<n;j++) {
            // The previous sublayer supplies the collapse weights for this one.
            mixes[j]=connect(xs[j],pass?layer.ffn:layer.att);
            collapse(xs[j],pass?layer.ffnNorm:layer.attNorm,x.data()+j*D);
        }
        if(!pass) attention(index,x.data(),y.data(),pos,n);
        else experts(index,xs,x.data(),y.data());
        for(int j=0;j<n;j++) combine(xs[j],mixes[j],y.data()+j*D);
        checkpoint();
    }
}
}
