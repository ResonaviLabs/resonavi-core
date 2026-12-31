#pragma once
// RVC v2 F0 training, a batch of equal-length, unpadded NCT examples. Include after Tensor and Tape.
// The only sample source here is the caller's eps input, re-read on every pass.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace rvenc {
constexpr int frames=36, channels=192, heads=2, dim=channels/heads;
constexpr int window=10, rels=2*window+1, elems=frames*channels;
constexpr float invScale=0.10206207261596575f; // 1/sqrt(96)
struct EncOut {T z,speaker,kl;};

// Each grid row handles one independent example in NCT order. Parameter
// reductions have one owner per element and sum across the entire batch.
inline dim3 grid(int n){return dim3((elems+255)/256,n);}
template<class P> __device__ __forceinline__ P row_ptr(P p,int stride=elems){
    return p?p+blockIdx.y*stride:nullptr;
}

inline void shape(T t,int n,int c,int h,int w=1){
    if(!t||t->n!=n||t->c!=c||t->h!=h||t->w!=w)
        throw std::runtime_error("Unexpected RVC encoder tensor shape");
}
template<int count,bool maximum=false>
__device__ __forceinline__ float reduce(float x){
    static_assert(count%32==0&&count<=1024);
    __shared__ float scratch[count/32];
    const unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int d=16;d;d>>=1){
        float b=__shfl_down_sync(0xffffffffu,x,d);
        x=maximum?fmaxf(x,b):x+b;
    }
    if(!lane)scratch[warp]=x;
    __syncthreads();
    x=lane<count/32?scratch[lane]:(maximum?-CUDART_INF_F:0.f);
    __syncthreads(); // all warps must finish reading before the next call
    #pragma unroll
    for(int d=16;d;d>>=1){
        float b=__shfl_down_sync(0xffffffffu,x,d);
        x=maximum?fmaxf(x,b):x+b;
    }
    return __shfl_sync(0xffffffffu,x,0);
}

__global__ void speaker_f(const float* table,float* out){
    out[blockIdx.x*256+threadIdx.x]=table[threadIdx.x]; // speaker ID 0
}
__global__ void speaker_b(float* table,const float* grad,int batch){
    float v=grad[threadIdx.x];
    for(int b=1;b<batch;++b)v+=grad[b*256+threadIdx.x];
    table[threadIdx.x]+=v;
}
inline T speaker_embedding(Tape& a){
    T table=a.param("g.emb_g.weight");
    if(!table||table->n<1)throw std::runtime_error("Empty speaker embedding");
    shape(table,table->n,256,1);
    T y=a.make(a.batch,256,1,1);
    auto s=a.stream;
    a.op([=]{speaker_f<<<y->n,256,0,s>>>(table->x,y->x);},
         [=]{if(table->g)speaker_b<<<1,256,0,s>>>(table->g,y->g,y->n);});
    return y;
}
__device__ __forceinline__ int pitch_id(float p){
    return p>=0.f&&p<256.f&&p==floorf(p)?int(p):-1;
}
__global__ void pitch_f(const float* table,const float* pitch,float* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<elems){
        int id=pitch_id(pitch[blockIdx.y*frames+i%frames]);
        y[blockIdx.y*elems+i]=id<0?CUDART_NAN_F:table[id*channels+i/frames];
    }
}
// One thread owns a channel for all frames, including repeated pitch IDs.
__global__ void pitch_b(float* table,const float* pitch,const float* grad,int batch){
    int c=threadIdx.x;
    for(int b=0;b<batch;++b)for(int t=0;t<frames;++t){
        int id=pitch_id(pitch[b*frames+t]);
        if(id>=0)table[id*channels+c]+=grad[b*elems+c*frames+t];
    }
}
inline T pitch_embedding(Tape& a,T pitch){
    T table=a.param("g.enc_p.emb_pitch.weight");
    shape(pitch,a.batch,1,frames);shape(table,256,channels,1);
    T y=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{pitch_f<<<grid(y->n),256,0,s>>>(table->x,pitch->x,y->x);},
         [=]{if(table->g)pitch_b<<<1,channels,0,s>>>(table->g,pitch->x,y->g,y->n);});
    return y;
}

// LayerNorm reduces channels separately at each time, with biased variance.
__global__ void norm_f(const float* x,const float* gamma,const float* beta,float* stats,float* y){
    int t=blockIdx.x,c=threadIdx.x,i=c*frames+t;
    x=row_ptr(x);y=row_ptr(y);stats=row_ptr(stats,2*frames);
    float v=c<channels?x[i]:0.f;
    float mean=reduce<256>(v)/channels;
    float d=c<channels?v-mean:0.f;
    float inv=rsqrtf(reduce<256>(d*d)/channels+1.e-5f);
    if(!c){stats[t]=mean;stats[t+frames]=inv;}
    if(c<channels)y[i]=(d*inv)*gamma[c]+beta[c];
}
__global__ void norm_dx(const float* x,const float* gamma,const float* stats,const float* dy,float* dx){
    int t=blockIdx.x,c=threadIdx.x,i=c*frames+t;
    x=row_ptr(x);dy=row_ptr(dy);dx=row_ptr(dx);stats=row_ptr(stats,2*frames);
    float inv=stats[frames+t];
    float z=c<channels?(x[i]-stats[t])*inv:0.f;
    float d=c<channels?dy[i]*gamma[c]:0.f;
    float m=reduce<256>(d)/channels;
    float r=reduce<256>(d*z)/channels;
    if(c<channels)dx[i]+=(d-m-r*z)*inv;
}
__global__ void norm_params(const float* x,const float* stats,const float* dy,float* dg,float* db,int batch){
    int c=threadIdx.x;
    float g=0.f,b=0.f;
    for(int n=0;n<batch;++n)for(int t=0;t<frames;++t){
        int i=n*elems+c*frames+t,j=n*2*frames+t;
        g+=dy[i]*((x[i]-stats[j])*stats[frames+j]);
        b+=dy[i];
    }
    if(dg)dg[c]+=g;
    if(db)db[c]+=b;
}
inline T norm(Tape& a,T x,const std::string& key){
    shape(x,a.batch,channels,frames);
    T g=a.param(key+".gamma"),b=a.param(key+".beta");
    shape(g,channels,1,1);shape(b,channels,1,1);
    T stats=a.make(a.batch,2,frames,1,false),y=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{norm_f<<<dim3(frames,y->n),256,0,s>>>(x->x,g->x,b->x,stats->x,y->x);},
         [=]{
            if(x->g)norm_dx<<<dim3(frames,y->n),256,0,s>>>(x->x,g->x,stats->x,y->g,x->g);
            if(g->g||b->g)norm_params<<<1,channels,0,s>>>(x->x,stats->x,y->g,g->g,b->g,y->n);
         });
    return y;
}

// Scores are [batch,head,query,key]. Flatten batch and head together.
// The relative term vanishes outside +/-10, while global attention remains.
__global__ void scores_f(const float* q,const float* k,const float* rk,float* prob){
    int row=blockIdx.x,t=row%frames,s=threadIdx.x;
    int start=(row/frames)*dim*frames;
    int rel=s-t+window;
    float score=-CUDART_INF_F;
    if(s<frames){
        float global=0.f,local=0.f;
        #pragma unroll 4
        for(int d=0;d<dim;++d){
            float a=q[start+d*frames+t]*invScale;
            global+=a*k[start+d*frames+s];
            if(rel>=0&&rel<rels)local+=a*rk[rel*dim+d];
        }
        score=global+local;
    }
    float peak=reduce<64,true>(score);
    float value=expf(score-peak);
    float sum=reduce<64>(value);
    if(s<frames)prob[row*frames+s]=value/sum;
}
__global__ void attention_f(const float* prob,const float* v,const float* rv,float* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    int c=(blockIdx.y*channels)+i/frames,t=i%frames,head=c/dim,d=c%dim;
    float global=0.f,local=0.f;
    #pragma unroll 4
    for(int s=0;s<frames;++s){
        float p=prob[(head*frames+t)*frames+s];
        global+=p*v[c*frames+s];
        int rel=s-t+window;
        if(rel>=0&&rel<rels)local+=p*rv[rel*dim+d];
    }
    y[blockIdx.y*elems+i]=global+local;
}
__global__ void scores_b(const float* prob,const float* v,const float* rv,const float* dy,float* ds){
    int row=blockIdx.x,t=row%frames,s=threadIdx.x;
    int start=(row/frames)*dim*frames,rel=s-t+window;
    float dp=0.f,p=0.f;
    if(s<frames){
        float global=0.f,local=0.f;
        #pragma unroll 4
        for(int d=0;d<dim;++d){
            float g=dy[start+d*frames+t];
            global+=g*v[start+d*frames+s];
            if(rel>=0&&rel<rels)local+=g*rv[rel*dim+d];
        }
        dp=global+local;p=prob[row*frames+s];
    }
    float dot=reduce<64>(dp*p);
    if(s<frames)ds[row*frames+s]=p*(dp-dot);
}
__global__ void attention_b(const float* prob,const float* ds,const float* q,const float* k,
                            const float* rk,const float* dy,float* dq,float* dk,float* dv){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    int c=(blockIdx.y*channels)+i/frames,t=i%frames,head=c/dim,d=c%dim;
    float gq=0.f,gqr=0.f,gk=0.f,gv=0.f;
    #pragma unroll 4
    for(int s=0;s<frames;++s){
        int row=(head*frames+t)*frames+s;
        int col=(head*frames+s)*frames+t;
        int rel=s-t+window;
        gq+=ds[row]*k[c*frames+s];
        if(rel>=0&&rel<rels)gqr+=ds[row]*rk[rel*dim+d];
        gk+=ds[col]*(q[c*frames+s]*invScale);
        gv+=prob[col]*dy[c*frames+s];
    }
    i+=blockIdx.y*elems;
    if(dq)dq[i]+=(gq+gqr)*invScale;
    if(dk)dk[i]+=gk;
    if(dv)dv[i]+=gv;
}
__global__ void relative_b(const float* prob,const float* ds,const float* q,const float* dy,
                           float* drk,float* drv,int batch){
    int rel=blockIdx.x,d=threadIdx.x;
    float gk=0.f,gv=0.f;
    for(int head=0;head<heads*batch;++head){
        #pragma unroll 4
        for(int t=0;t<frames;++t){
            int s=t+rel-window;
            if(s<0||s>=frames)continue;
            int ix=(head*frames+t)*frames+s;
            int i=(head*dim+d)*frames+t;
            gk+=ds[ix]*(q[i]*invScale);
            gv+=prob[ix]*dy[i];
        }
    }
    if(drk)drk[rel*dim+d]+=gk;
    if(drv)drv[rel*dim+d]+=gv;
}
inline T attention(Tape& a,T q,T k,T v,T rk,T rv){
    shape(q,a.batch,channels,frames);shape(k,a.batch,channels,frames);shape(v,a.batch,channels,frames);
    shape(rk,1,rels,dim);shape(rv,1,rels,dim);
    T prob=a.make(a.batch,heads,frames,frames,false);
    T ds=a.make(a.batch,heads,frames,frames,false);
    T y=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{
        scores_f<<<y->n*heads*frames,64,0,s>>>(q->x,k->x,rk->x,prob->x);
        attention_f<<<grid(y->n),256,0,s>>>(prob->x,v->x,rv->x,y->x);
    },[=]{
        scores_b<<<y->n*heads*frames,64,0,s>>>(prob->x,v->x,rv->x,y->g,ds->x);
        attention_b<<<grid(y->n),256,0,s>>>(prob->x,ds->x,q->x,k->x,rk->x,y->g,q->g,k->g,v->g);
        if(rk->g||rv->g)relative_b<<<rels,dim,0,s>>>(prob->x,ds->x,q->x,y->g,rk->g,rv->g,y->n);
    });
    return y;
}

// WaveNet gate: tanh(first half) * sigmoid(second half). x already
// includes the corresponding broadcast speaker projection.
template<bool backward>
__global__ void gate_kernel(const float* x,float* y,const float* dy,float* dx){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    x=row_ptr(x,2*elems);dx=row_ptr(dx,2*elems);
    y=row_ptr(y);dy=row_ptr(dy);
    float t=tanhf(x[i]),s=1.f/(1.f+expf(-x[i+elems]));
    if constexpr(backward){
        dx[i]+=dy[i]*s*(1.f-t*t);
        dx[i+elems]+=dy[i]*t*s*(1.f-s);
    }else y[i]=t*s;
}
inline T gate(Tape& a,T x){
    shape(x,a.batch,2*channels,frames);
    T y=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{gate_kernel<false><<<grid(y->n),256,0,s>>>(x->x,y->x,nullptr,nullptr);},
         [=]{if(x->g)gate_kernel<true><<<grid(y->n),256,0,s>>>(x->x,nullptr,y->g,x->g);});
    return y;
}
__global__ void flip_kernel(const float* x,float* y,bool backward){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    x=row_ptr(x);y=row_ptr(y);
    int j=(channels-1-i/frames)*frames+i%frames;
    if(backward)y[j]+=x[i];
    else y[j]=x[i];
}
inline T flip(Tape& a,T x){
    shape(x,a.batch,channels,frames);
    T y=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{flip_kernel<<<grid(y->n),256,0,s>>>(x->x,y->x,false);},
         [=]{if(x->g)flip_kernel<<<grid(y->n),256,0,s>>>(y->g,x->g,true);});
    return y;
}
__global__ void sample_f(const float* stats,const float* eps,float* z){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    stats=row_ptr(stats,2*elems);eps=row_ptr(eps);z=row_ptr(z);
    if(i<elems)z[i]=stats[i]+eps[i]*expf(stats[i+elems]);
}
__global__ void sample_b(const float* stats,const float* eps,const float* dz,float* dstats,float* deps){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    stats=row_ptr(stats,2*elems);dstats=row_ptr(dstats,2*elems);
    dz=row_ptr(dz);eps=row_ptr(eps);deps=row_ptr(deps);
    float sig=expf(stats[i+elems]);
    if(dstats){
        dstats[i]+=dz[i];
        dstats[i+elems]+=dz[i]*eps[i]*sig;
    }
    if(deps)deps[i]+=dz[i]*sig;
}
inline T sample(Tape& a,T stats,T eps){
    shape(stats,a.batch,2*channels,frames);shape(eps,a.batch,channels,frames);
    T z=a.make(a.batch,channels,frames,1);
    auto s=a.stream;
    a.op([=]{sample_f<<<grid(z->n),256,0,s>>>(stats->x,eps->x,z->x);},
         [=]{sample_b<<<grid(z->n),256,0,s>>>(stats->x,eps->x,z->g,stats->g,eps->g);});
    return z;
}
// Sum over latent channels, then average over unmasked time and examples.
// logs_q has two gradient paths: this direct term and the sampled z.
__global__ void kl_f(const float* zp,const float* p,const float* q,float* loss,int batch){
    float sum=0.f;
    for(int b=0;b<batch;++b){
        for(int i=threadIdx.x;i<elems;i+=256){
            int j=b*2*elems+i;
            float delta=zp[b*elems+i]-p[j],lp=p[j+elems];
            sum+=lp-q[j+elems]-.5f+.5f*delta*delta*expf(-2.f*lp);
        }
    }
    float total=reduce<256>(sum);
    if(threadIdx.x==0)*loss=total/(batch*frames);
}
__global__ void kl_b(const float* zp,const float* p,const float* dl,float* dzp,float* dp,float* dq){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=elems)return;
    zp=row_ptr(zp);dzp=row_ptr(dzp);
    p=row_ptr(p,2*elems);dp=row_ptr(dp,2*elems);dq=row_ptr(dq,2*elems);
    float scale=*dl/(int(gridDim.y)*frames),delta=zp[i]-p[i],prec=expf(-2.f*p[i+elems]);
    float g=scale*delta*prec;
    if(dzp)dzp[i]+=g;
    if(dp){
        dp[i]-=g;
        dp[i+elems]+=scale*(1.f-delta*delta*prec);
    }
    if(dq)dq[i+elems]-=scale;
}
inline T kl_loss(Tape& a,T zp,T p,T q){
    shape(zp,a.batch,channels,frames);shape(p,a.batch,2*channels,frames);shape(q,a.batch,2*channels,frames);
    T y=a.make(1,1,1,1);
    auto s=a.stream;
    a.op([=]{kl_f<<<1,256,0,s>>>(zp->x,p->x,q->x,y->x,zp->n);},
         [=]{kl_b<<<grid(zp->n),256,0,s>>>(zp->x,p->x,y->g,zp->g,p->g,q->g);});
    return y;
}

inline T prior(Tape& a,T phone,T pitch){
    shape(phone,a.batch,768,frames);
    T x=a.conv(phone,"g.enc_p.emb_phone");
    T emb=pitch_embedding(a,pitch);
    x=a.act(a.scale(a.add(x,emb),std::sqrt(float(channels))),.1f);
    const std::string prefix="g.enc_p.encoder.";
    for(int layer=0;layer<6;++layer){
        std::string idx=std::to_string(layer);
        auto att=prefix+"attn_layers."+idx+".";
        T q=a.conv(x,att+"conv_q");
        T k=a.conv(x,att+"conv_k");
        T v=a.conv(x,att+"conv_v");
        T rk=a.param(att+"emb_rel_k"),rv=a.param(att+"emb_rel_v");
        T mixed=attention(a,q,k,v,rk,rv);
        T residual=a.conv(mixed,att+"conv_o");
        x=norm(a,a.add(x,residual),prefix+"norm_layers_1."+idx);
        auto ff=prefix+"ffn_layers."+idx+".";
        T hidden=a.act(a.conv(x,ff+"conv_1",1,1),0.f);
        residual=a.conv(hidden,ff+"conv_2",1,1);
        x=norm(a,a.add(x,residual),prefix+"norm_layers_2."+idx);
    }
    return a.conv(x,"g.enc_p.proj");
}
inline T wavenet(Tape& a,T x,T speaker,const std::string& key,int layers){
    T cond=a.conv(speaker,key+".cond_layer");
    shape(cond,a.batch,2*channels*layers,1);
    T output=nullptr;
    for(int i=0;i<layers;++i){
        auto idx=std::to_string(i);
        T in=a.conv(x,key+".in_layers."+idx,1,2);
        T bias=a.slice(cond,i*2*channels,2*channels);
        T acts=gate(a,a.add(in,bias));
        T skip=a.conv(acts,key+".res_skip_layers."+idx);
        if(i+1<layers){
            x=a.add(x,a.slice(skip,0,channels));
            skip=a.slice(skip,channels,channels);
        }
        output=output?a.add(output,skip):skip;
    }
    return output;
}
inline T flow(Tape& a,T x,T speaker){
    for(int i=0;i<4;++i){
        auto prefix="g.flow.flows."+std::to_string(2*i);
        T left=a.slice(x,0,channels/2),right=a.slice(x,channels/2,channels/2);
        T h=a.conv(left,prefix+".pre");
        h=wavenet(a,h,speaker,prefix+".enc",3);
        T shift=a.conv(h,prefix+".post");
        x=flip(a,a.cat(left,a.add(shift,right)));
    }
    return x;
}
inline EncOut encode(Tape& a){
    T phone=a.input("phone"),pitch=a.input("pitch"),spec=a.input("spec"),eps=a.input("eps");
    shape(spec,a.batch,1025,frames);
    T speaker=speaker_embedding(a);
    T p=prior(a,phone,pitch);
    T h=a.conv(spec,"g.enc_q.pre");
    h=wavenet(a,h,speaker,"g.enc_q.enc",16);
    T q=a.conv(h,"g.enc_q.proj");
    T z=sample(a,q,eps);
    T zp=flow(a,z,speaker);
    T kl=kl_loss(a,zp,p,q);
    return {z,speaker,kl};
}
} // namespace rvenc
using rvenc::EncOut;
using rvenc::encode;
