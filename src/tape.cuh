#pragma once
#include <cuda_runtime.h>
#include <cufft.h>
#include <windows.h>
#include <cmath>
#include <array>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <random>
#include <chrono>
#include <iomanip>
#include <cstdint>
#include <cstdlib>
using std::string;
using std::vector;
inline void cu(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
inline void require(bool ok,string s){if(!ok)throw std::runtime_error(s);}
struct Tensor {
    int n,c,h,w;
    float *x,*g;
    int size()const{return n*c*h*w;}
};
using T=Tensor*;
inline int blocks(int n){return (n+255)/256;}
struct Arena {
    struct Page{float* p;size_t n,used;};
    vector<Page> pages;
    // Optional first slab for a known fixed-shape region. The ordinary
    // allocator still grows on demand when a model exceeds the estimate.
    size_t firstPage=0;
    float* take(size_t len){
        len=(len+63)&~size_t(63);
        for(auto& p:pages)if(p.used+len<=p.n){
            auto r=p.p+p.used;p.used+=len;return r;
        }
        {
            size_t count=std::max<size_t>(len,8*1024*1024);
            if(pages.empty())count=std::max(count,firstPage);
            float* p=nullptr;cu(cudaMalloc(&p,count*4));
            try{pages.push_back({p,count,0});}
            catch(...){cudaFree(p);throw;}
        }
        auto& p=pages.back();auto r=p.p+p.used;p.used+=len;return r;
    }
    size_t bytes()const{size_t sum=0;for(auto p:pages)sum+=p.n*4;return sum;}
    void clear(cudaStream_t s){for(auto p:pages)cu(cudaMemsetAsync(p.p,0,p.used*4,s));}
    ~Arena(){for(auto p:pages)cudaFree(p.p);}
};
struct ConvBackend;
struct Tape{
    using Call=std::function<void()>;
    cudaStream_t stream;
    ConvBackend& backend;
    int batch=1;
    Arena vals,grads,discVals,discGrads,reversePool;
    // Only track the decoder DAG. It contains no views, and its only
    // externally consumed value is the output waveform.
    bool planning=false,packedSigns=false,compactCritic=true;
    bool activationCheckpoint=false,poolOptimize=false;
    int checkpointSegments=0;
    size_t checkpointLogicalBytes=0,checkpointPoolBytes=0,poolSharedBytes=0;
    // Decoder forward temporaries and the reverse slots have no contents
    // spanning either critic execution. Replay regenerates the checkpoint
    // cache after the last critic has finished. All phases use one stream.
    float* scratch(size_t words,bool reverse=false){
        if(!poolOptimize)return (reverse?reversePool:vals).take(words);
        poolSharedBytes+=4*words;
        return (reverse?discGrads:discVals).take(words);
    }
    int replayBegin=-1;
    struct CacheSlot{float* p;size_t words;int last;};
    vector<CacheSlot> replaySlots;
    // The cache stores leaky-ReLU sign masks and convolution inputs. Every
    // branch is replayed and differentiated before the next one starts.
    float* cache(size_t words){
        if(replayBegin<0)return vals.take(words);
        checkpointLogicalBytes+=4*words;
        CacheSlot* best=nullptr;
        for(auto& slot:replaySlots)
            if(slot.last!=checkpointSegments&&slot.words>=words&&(!best||slot.words<best->words))
                best=&slot;
        if(!best){
            replaySlots.push_back({scratch(words),words,checkpointSegments});
            checkpointPoolBytes+=4*words;
            return replaySlots.back().p;
        }
        best->last=checkpointSegments;
        return best->p;
    }
    struct Live {T t;int birth,consumer;bool keep=false;};
    std::map<T,Live> active;
    void use(T t,bool retain=false){
        auto it=active.find(t);
        if(it!=active.end()){
            it->second.consumer=mark();
            it->second.keep|=retain;
        }
    }
    void beginResidual(T input){
        if(!activationCheckpoint)return;
        require(planning&&replayBegin<0&&active.count(input),"bad residual checkpoint input");
        // This is the only activation entering the branch. The three
        // branches of a stage share a single full-precision boundary value.
        use(input,true);
        replayBegin=mark();
    }
    void endResidual(){
        if(!activationCheckpoint)return;
        int first=replayBegin,last=mark();
        require(first>=0&&first<last,"empty residual checkpoint");
        // Full-precision convolutions retain ordinary activations instead of
        // half inputs and bit masks. Assign their values to the same cache.
        for(const auto& p:active){
            const auto& life=p.second;
            if(life.birth>=first&&life.keep)
                life.t->x=cache(life.t->size());
        }
        // No noise, optimizer updates, accumulation or input selection is
        // permitted inside the branch. Only the forward calls are replayed.
        op({},[this,first,last]{fwd(first,last);});
        replayBegin=-1;
        ++checkpointSegments;
    }
    void finishPlan(T output){
        require(replayBegin<0,"unclosed residual checkpoint");
        planning=false;
        require(active.erase(output)==1,"decoder plan: bad output");
        output->x=vals.take(output->size());
        output->g=grads.take(output->size());
        vector<Live> order;
        for(auto& p:active)order.push_back(p.second);
        // Addition, division and pre-activation values are dead after their
        // forward consumers. Only keep operands needed by the backward kernels.
        std::sort(order.begin(),order.end(),[](Live a,Live b){return a.birth<b.birth;});
        struct Slot{int n,busy;float* p;};
        vector<Slot> slots;
        for(auto life:order){
            auto t=life.t;
            if(life.keep){if(!t->x)t->x=vals.take(t->size());continue;}
            Slot* best=nullptr;
            for(auto& slot:slots)if(slot.busy<life.birth&&slot.n>=t->size()&&(!best||slot.n<best->n))best=&slot;
            if(!best){
                slots.push_back({t->size(),life.consumer,scratch(t->size())});
                best=&slots.back();
            }
            best->busy=life.consumer;
            t->x=best->p;
        }
        slots.clear();
        std::sort(order.begin(),order.end(),[](Live a,Live b){
            return a.consumer!=b.consumer?a.consumer>b.consumer:a.birth>b.birth;
        });
        for(auto life:order){
            int n=life.t->size();
            require(life.consumer>life.birth,"decoder plan: unused tensor");
            Slot* best=nullptr;
            for(auto& slot:slots)
                if(slot.busy>life.consumer&&slot.n>=n&&(!best||slot.n<best->n))best=&slot;
            if(!best){
                slots.push_back({n,life.birth,scratch(n,true)});
                best=&slots.back();
            }
            best->busy=life.birth;
            float* ptr=life.t->g=best->p;
            auto& b=ops.at(life.consumer).second;
            auto prev=std::move(b);auto s=stream;
            b=[=]{cu(cudaMemsetAsync(ptr,0,n*4,s));prev();};
        }
        active.clear();
    }
    vector<std::unique_ptr<Tensor>> meta;
    std::map<string,T> params,inputs,normal;
    vector<std::pair<Call,Call>> ops;
    explicit Tape(cudaStream_t s,ConvBackend& b,int n=1):stream(s),backend(b),batch(n){}
    T record(int n,int c,int h,int w,float* x,float* g){
        meta.push_back(std::make_unique<Tensor>(Tensor{n,c,h,w,x,g}));return meta.back().get();
    }
    T make(int n,int c,int h,int w,bool grad=true){
        int64_t sz=int64_t(n)*c*h*w;
        require(sz>0&&sz<=268435456,"invalid shape");
        auto x=planning&&grad?nullptr:vals.take(sz);
        // During planning g is a non-null marker. No kernel runs until
        // finishPlan binds a disjoint slot for every overlapping lifetime.
        auto t=record(n,c,h,w,x,grad?(planning?reinterpret_cast<float*>(this):grads.take(sz)):nullptr);
        if(planning&&grad)active.emplace(t,Live{t,mark(),-1});
        return t;
    }
    T like(T a,bool grad=true){return make(a->n,a->c,a->h,a->w,grad);}
    T detach(T a){return record(a->n,a->c,a->h,a->w,a->x,nullptr);}
    T lookup(const std::map<string,T>& m,const string& key){
        auto it=m.find(key);require(it!=m.end(),"missing tensor "+key);return it->second;
    }
    T input(const string& key){return lookup(inputs,key);}
    T param(const string& key){return lookup(params,key);}
    void op(Call f,Call b={}){ops.emplace_back(std::move(f),std::move(b));}
    void fwd(int i,int j){for(;i<j;i++)if(ops[i].first)ops[i].first();}
    void bwd(int i,int j){while(j>i){--j;if(ops[j].second)ops[j].second();}}
    int mark(){return int(ops.size());}
    T conv(T x,string key,int stride=1,int pad=0,int dilation=1,int groups=1,bool transpose=false,bool train=true);
    T weight(const string& key,bool train);
    T unary(T a,int kind,float f);
    T act(T x,float f){return unary(x,0,f);}
    T scale(T x,float f){return unary(x,1,f);}
    T actTanh(T x){return unary(x,2,0);}
    T div3(T x){return unary(x,3,0);}
    T binary(T a,T b,int kind);
    T add(T a,T b){return binary(a,b,0);}
    T mul(T a,T b){return binary(a,b,1);}
    T slice(T a,int channel,int count);
    T cat(T a,T b);
};
namespace tr {
__device__ __forceinline__ float sum256(float a){
    __shared__ float scratch[8];
    for(int offset=16;offset;offset>>=1)a+=__shfl_down_sync(0xffffffff,a,offset);
    if(!(threadIdx.x&31))scratch[threadIdx.x>>5]=a;
    __syncthreads();
    a=threadIdx.x<8?scratch[threadIdx.x]:0;
    for(int offset=16;offset;offset>>=1)a+=__shfl_down_sync(0xffffffff,a,offset);
    if(!threadIdx.x)scratch[0]=a;
    __syncthreads();return scratch[0];
}
template<bool Back>
__global__ void norm(Tensor v,Tensor g,Tensor y,float* normBuf){
    int row=blockIdx.x,len=v.c*v.h*v.w,base=row*len;
    float s=0;
    for(int j=threadIdx.x;j<len;j+=256){
        int i=base+j;
        s+=v.x[i]*(Back?y.g[i]:v.x[i]);
    }
    float dot=sum256(s);
    float n=Back?normBuf[row]:sqrtf(dot);
    float scale=g.x[row]/n;
    if(!threadIdx.x){
        if(Back)g.g[row]=dot/n;
        else normBuf[row]=n;
    }
    for(int j=threadIdx.x;j<len;j+=256){
        int i=base+j;
        if(Back)v.g[i]=scale*(y.g[i]-v.x[i]*(dot/(n*n)));
        else y.x[i]=scale*v.x[i];
    }
}
template<bool Back>
__global__ void unary(Tensor a,Tensor y,int k,float f,unsigned* signs){
    int i=256*blockIdx.x+threadIdx.x;
    // Preserve the FP32 sign of each leaky ReLU for the backward pass,
    // including positive activations which cast to zero in FP16.
    if(!Back&&signs){
        unsigned bits=__ballot_sync(0xffffffff,i<a.n*a.c*a.h*a.w&&a.x[i]>0.f);
        if((i&31)==0&&i<a.n*a.c*a.h*a.w)signs[i>>5]=bits;
    }
    if(i>=a.n*a.c*a.h*a.w)return;
    if(!Back){
        float x=a.x[i];
        y.x[i]=k==0?(x>0.f?x:f*x):k==1?f*x:k==2?tanhf(x):x/3.f;
    }
    else {
        float g=y.g[i];
        a.g[i]+=k==0?((signs?((signs[i>>5]>>(i&31))&1u):y.x[i]>0.f)?g:f*g):k==1?f*g:k==2?g*(1.f-y.x[i]*y.x[i]):g/3.f;
    }
}
template<bool Back>
__global__ void binary(Tensor a,Tensor b,Tensor y,bool mul,bool broad){
    int i=256*blockIdx.x+threadIdx.x;
    if(i>=a.n*a.c*a.h*a.w)return;
    int j=broad?i/(a.h*a.w):i;
    if(!Back)y.x[i]=mul?a.x[i]*b.x[j]:a.x[i]+b.x[j];
    else{
        if(a.g)a.g[i]+=mul?y.g[i]*b.x[j]:y.g[i];
        if(b.g&&!broad)b.g[i]+=mul?y.g[i]*a.x[i]:y.g[i];
    }
}
__global__ void bcast(Tensor a,Tensor b,Tensor y,bool mul){
    int start=blockIdx.x*a.h*a.w;
    float v=0;
    for(int i=threadIdx.x;i<a.h*a.w;i+=256)v+=y.g[start+i]*(mul?a.x[start+i]:1.f);
    float s=sum256(v);
    if(!threadIdx.x)b.g[blockIdx.x]+=s;
}
__global__ void accumulate(float* dst,const float* src,int n){
    int i=256*blockIdx.x+threadIdx.x;
    if(i<n)dst[i]+=src[i];
}
}
inline T Tape::weight(const string& key,bool train){
    if(params.count(key+".weight"))return param(key+".weight");
    const string tag=(train?"t":"f")+key;
    if(normal.count(tag))return normal.at(tag);
    T v=param(key+".weight_v"),g=param(key+".weight_g");
    require(g->size()==v->n,"weight norm shape "+key);
    // A weight_norm tensor is the sole user of its underlying vector.
    // Reduce the raw derivative first, then transform that buffer in place.
    T y=record(v->n,v->c,v->h,v->w,vals.take(v->size()),train?v->g:nullptr);
    auto s=stream;float* tmp=vals.take(v->n);
    op([=]{tr::norm<false><<<v->n,256,0,s>>>(*v,*g,*y,tmp);},
       [=]{if(train)tr::norm<true><<<v->n,256,0,s>>>(*v,*g,*y,tmp);});
    normal[tag]=y;return y;
}
inline T Tape::unary(T a,int k,float f){
    use(a);
    auto y=like(a,a->g!=nullptr);auto s=stream;
    auto signs=planning&&packedSigns&&y->g&&k==0?reinterpret_cast<unsigned*>(cache((a->size()+31)/32)):nullptr;
    if(planning&&y->g&&!signs&&(k==0||k==2))active.at(y).keep=true;
    op([=]{tr::unary<false><<<blocks(a->size()),256,0,s>>>(*a,*y,k,f,signs);},
       [=]{if(y->g)tr::unary<true><<<blocks(a->size()),256,0,s>>>(*a,*y,k,f,signs);});
    return y;
}
inline T Tape::binary(T a,T b,int k){
    use(a,k!=0);use(b,k!=0);
    auto s=stream;
    bool broad=a->size()!=b->size();
    require(!broad||b->size()==a->n*a->c,"invalid broadcast");
    auto y=like(a,a->g||b->g);
    op([=]{tr::binary<false><<<blocks(a->size()),256,0,s>>>(*a,*b,*y,k,broad);},
       [=]{if(y->g){
        tr::binary<true><<<blocks(a->size()),256,0,s>>>(*a,*b,*y,k,broad);
        if(broad&&b->g)tr::bcast<<<a->n*a->c,256,0,s>>>(*a,*b,*y,k);
    }});return y;
}
// Copy a contiguous channel subset inside each batch row. The adjoint
// adds into the row, as the same slice can feed residual and coupling paths.
template<bool Back,bool Scatter>
__global__ void channelCopy(Tensor full,Tensor part,int offset){
    int j=blockIdx.x*256+threadIdx.x;
    int row=part.c*part.h*part.w;
    if(j>=part.n*row)return;
    int i=(j/row)*full.c*full.h*full.w+offset+j%row;
    if constexpr(Back){
        if constexpr(Scatter)part.g[j]+=full.g[i];else full.g[i]+=part.g[j];
    }else{
        if constexpr(Scatter)full.x[i]=part.x[j];else part.x[j]=full.x[i];
    }
}
inline T Tape::slice(T a,int channel,int count){
    require(channel>=0&&count>0&&channel+count<=a->c,"bad slice");
    int start=channel*a->h*a->w;
    if(a->n==1)return record(1,count,a->h,a->w,a->x+start,a->g?a->g+start:nullptr);
    auto y=make(a->n,count,a->h,a->w,a->g!=nullptr);auto s=stream;
    op([=]{channelCopy<false,false><<<blocks(y->size()),256,0,s>>>(*a,*y,start);},
       [=]{if(a->g)channelCopy<true,false><<<blocks(y->size()),256,0,s>>>(*a,*y,start);});
    return y;
}
inline T Tape::cat(T a,T b){
    require(a->n==b->n&&a->h==b->h&&a->w==b->w,"bad cat");
    T y=make(a->n,a->c+b->c,a->h,a->w,a->g||b->g);
    auto s=stream;
    if(a->n>1){
        int start=a->c*a->h*a->w;
        op([=]{
            channelCopy<false,true><<<blocks(a->size()),256,0,s>>>(*y,*a,0);
            channelCopy<false,true><<<blocks(b->size()),256,0,s>>>(*y,*b,start);
        },[=]{
            if(a->g)channelCopy<true,true><<<blocks(a->size()),256,0,s>>>(*y,*a,0);
            if(b->g)channelCopy<true,true><<<blocks(b->size()),256,0,s>>>(*y,*b,start);
        });
        return y;
    }
    op([=]{
        cu(cudaMemcpyAsync(y->x,a->x,a->size()*4,cudaMemcpyDeviceToDevice,s));
        cu(cudaMemcpyAsync(y->x+a->size(),b->x,b->size()*4,cudaMemcpyDeviceToDevice,s));},
       [=]{
        if(a->g)tr::accumulate<<<blocks(a->size()),256,0,s>>>(a->g,y->g,a->size());
        if(b->g)tr::accumulate<<<blocks(b->size()),256,0,s>>>(b->g,y->g+a->size(),b->size());});
    return y;
}
