#pragma once
inline T Tape::conv(T x,string key,int stride,int pad,int dilation,int groups,bool transpose,bool train){
    T w=weight(key,train);
    // emb_phone is a Linear in the reference network.
    const bool mixed=backend.api->format!=train_conv::fp32&&groups==1&&
                     w->n%8==0&&w->c%8==0&&key!="g.enc_p.emb_phone";
    use(x,train&&!mixed);
    T b=params.count(key+".bias")?param(key+".bias"):nullptr;
    try{return backend.conv(*this,x,w,b,stride,pad,dilation,groups,transpose,train,mixed);}
    catch(const std::exception& e){throw std::runtime_error(key+": "+e.what());}
}
inline T decode(Tape& a,T z,T speaker){
    const string d="g.dec.";
    if(a.poolOptimize){
        // A 36-frame RVC discriminator uses about 10 MiB of activations
        // per item across the real and generated branches, plus normalized
        // weights. A single front slab avoids accumulating differently
        // shaped pages across periods. Additional allocations remain valid.
        size_t mib=1024u*1024u/sizeof(float);
        a.discGrads.firstPage=size_t(a.batch)*(a.compactCritic?10:20)*mib;
        a.discVals.firstPage=a.discGrads.firstPage+32*mib;
    }
    T src=a.actTanh(a.conv(a.input("sine"),d+"m_source.l_linear"));
    T x=a.add(a.conv(z,d+"conv_pre",1,3),a.conv(speaker,d+"cond"));
    const int strides[]={12,10,2,2};
    int harm=480;
    for(int i=0;i<4;i++){
        const string id=std::to_string(i);
        const int s=strides[i];
        x=a.conv(a.act(x,.1f),d+"ups."+id,s,s/2,1,1,true);
        harm/=s;
        x=a.add(x,a.conv(src,d+"noise_convs."+id,harm,harm/2));
        T sum=nullptr;
        for(int branch=0;branch<3;branch++){
            const int radius=1+2*branch;
            string k=d+"resblocks."+std::to_string(3*i+branch)+".";
            T h=x;
            a.beginResidual(x);
            for(int j=0;j<3;j++){
                const auto suffix=std::to_string(j);
                int dil=2*j+1;
                T t=a.conv(a.act(h,.1f),k+"convs1."+suffix,1,radius*dil,dil);
                t=a.conv(a.act(t,.1f),k+"convs2."+suffix,1,radius);
                h=a.add(t,h);
            }
            a.endResidual();
            sum=sum?a.add(sum,h):h;
        }
        x=a.div3(sum);
    }
    T y=a.actTanh(a.conv(a.act(x,.01f),d+"conv_post",1,3));
    require(y->size()==17280*a.batch,"bad decoder output length");
    return y;
}
namespace loss {
template<bool Back>
__global__ void padPeriod(Tensor x,Tensor y){
    int j=blockIdx.x*256+threadIdx.x,n=x.h,m=y.h*y.w;
    int b=j/(Back?n:m), i=j%(Back?n:m);
    if(b>=x.n)return;
    if(Back){
        int other=2*n-2-i;
        x.g[j]+=y.g[b*m+i]+((other>=n&&other<m)?y.g[b*m+other]:0.f);
    }else y.x[j]=x.x[b*n+(i<n?i:2*n-2-i)];
}
inline T period(Tape& a,T x,int p){
    if(p==1)return x;
    T y=a.make(x->n,1,(x->h+p-1)/p,p,x->g!=nullptr);
    auto s=a.stream;
    a.op([=]{padPeriod<false><<<blocks(y->size()),256,0,s>>>(*x,*y);},
         [=]{if(y->g)padPeriod<true><<<blocks(x->size()),256,0,s>>>(*x,*y);});
    return y;
}
__global__ void diff(const float* pred,const float* ref,float* grad,int n,float scale,float target,float* partial){
    float sum=0;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=256*gridDim.x){
        float delta=pred[i]-(ref?ref[i]:target);
        sum+=ref?fabsf(delta):delta*delta;
        if(grad)grad[i]+=scale*(ref?float((delta>0)-(delta<0)):2.f*delta);
    }
    float v=tr::sum256(sum);
    if(!threadIdx.x)partial[blockIdx.x]=v;
}
__global__ void finish(const float* partial,int len,float scale,float* scalar){
    float sum=tr::sum256(threadIdx.x<len?partial[threadIdx.x]:0.f);
    if(!threadIdx.x)*scalar+=sum*scale;
}
inline T zero(Tape& a){
    T x=a.make(1,1,1,1,false);auto s=a.stream;
    a.op([=]{cu(cudaMemsetAsync(x->x,0,4,s));});return x;
}
// Seed all requested loss derivatives during the forward pass. Reduction
// scalars are retained solely for diagnostics; gradients never reach the target.
inline void error(Tape& a,T sum,T pred,T ref,float weight,float target=0){
    if(ref)require(pred->size()==ref->size(),"loss shape");
    int n=pred->size(),k=std::min(256,blocks(n));
    auto part=a.vals.take(k);auto s=a.stream;
    a.op([=]{
        diff<<<k,256,0,s>>>(pred->x,ref?ref->x:nullptr,pred->g,n,weight/n,target,part);
        finish<<<1,256,0,s>>>(part,k,weight/n,sum->x);
    });
}
// Each discriminator convolution has just one consumer of its preactivation.
// Its backward reads the convolution input, weights and dY, never Y. Keep
// the activated value for feature matching and accumulate all downstream
// gradients before applying the leaky slope in place.
template<bool Back>
__global__ void leaky(float* x,float* grad,int count){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count)return;
    if(Back){if(!(x[i]>0.f))grad[i]*=.1f;}
    else if(!(x[i]>0.f))x[i]*=.1f;
}
inline T criticActivation(Tape& a,T y){
    if(!a.compactCritic)return a.act(y,.1f);
    auto s=a.stream;
    a.op([=]{leaky<false><<<blocks(y->size()),256,0,s>>>(y->x,y->g,y->size());},
         [=]{if(y->g)leaky<true><<<blocks(y->size()),256,0,s>>>(y->x,y->g,y->size());});
    return y;
}
inline vector<T> disc(Tape& a,T x,int idx,bool train){
    int periods[]={1,2,3,5,7,11,17,23,37};
    const string prefix="d.discriminators."+std::to_string(idx)+".";
    x=period(a,x,periods[idx]);
    vector<T> f;
    for(int j=0;j<(idx?5:6);++j){
        int stride=idx?(j<4?3:1):((j==0||j==5)?1:4);
        int group=idx||j==0||j==5?1:(1<<(2*j));
        int pad=idx?2:(j==0?7:j==5?2:20);
        x=criticActivation(a,a.conv(x,prefix+"convs."+std::to_string(j),stride,pad,1,group,false,train));
        f.push_back(x);
    }
    f.push_back(a.conv(x,prefix+"conv_post",1,1,1,1,false,train));return f;
}
inline void runCritic(Tape& a,T generated,bool train,T sum,T fm,int i){
    auto real=a.input("wave");
        auto r=disc(a,real,i,train);
        auto f=disc(a,generated,i,train);
        if(train){
            error(a,sum,r.back(),nullptr,1,1);
            error(a,sum,f.back(),nullptr,1,0);
        }else{
            error(a,sum,f.back(),nullptr,1,1);
            for(size_t j=0;j<f.size();j++)error(a,fm,f[j],r[j],2);
        }
}
// Each discriminator's two branches must share the same weight gradient.
// Different periods are independent until the AdamW update. Process each
// forward/backward pair on the same stream and recycle the scratch pages.
inline void discriminate(Tape& a,T generated,bool train,T sum,T fm=nullptr){
    auto s=a.stream;
    for(int i=8;i>=0;--i){
        auto part=std::make_shared<Tape>(s,a.backend,a.batch);
        part->compactCritic=a.compactCritic;
        part->params=a.params;
        part->inputs=a.inputs;
        part->vals.pages.swap(a.discVals.pages);
        part->grads.pages.swap(a.discGrads.pages);
        for(auto& p:part->vals.pages)p.used=0;
        for(auto& p:part->grads.pages)p.used=0;
        runCritic(*part,generated,train,sum,fm,i);
        auto reset=part->grads.pages;
        part->vals.pages.swap(a.discVals.pages);
        part->grads.pages.swap(a.discGrads.pages);
        a.op([=]{
            for(auto p:reset)if(p.used)cu(cudaMemsetAsync(p.p,0,p.used*4,s));
            part->fwd(0,part->mark());
            part->bwd(0,part->mark());
        });
    }
}
}
