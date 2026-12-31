#pragma once
// Include after the Tensor, T and Tape definitions. Construct and warm up
// outside CUDA graph capture. A backend and all its tape ops share one stream.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "grad_scaler.cuh"
#include <cstdint>
#include <climits>
#include <memory>
#include <stdexcept>
#include <string>

namespace train_conv {
// cuDNN 9 legacy C ABI for Windows x64. No cuDNN import library is needed.
// https://docs.nvidia.com/deeplearning/cudnn/backend/v9.19.0/api/cudnn-cnn-library.html
using Handle=void*;
using Desc=void*;
using Status=int;
using Create=Status (WINAPI*)(void**);
using Destroy=Status (WINAPI*)(void*);
using Set4=Status (WINAPI*)(Desc,int,int,int,int,int,int);
using SetConv=Status (WINAPI*)(Desc,int,int,int,int,int,int,int,int);
using SetInt=Status (WINAPI*)(Desc,int);
using Size=Status (WINAPI*)(Handle,Desc,Desc,Desc,Desc,int,std::size_t*);
using Exec=Status (WINAPI*)(Handle,const void*,Desc,const void*,Desc,const void*,Desc,
                            int,void*,std::size_t,const void*,Desc,void*);
constexpr int nchw=0,fp32=0,crossCorrelation=1,fmaMath=3;
constexpr int fp16=2,bf16=9,tensorOpMath=1;
constexpr int fp16Scale=8;
constexpr std::size_t cap=128u<<20;
inline void cudaCheck(cudaError_t e,const char* what) {
    if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}

struct Api {
    HMODULE library=nullptr;
    Handle handle=nullptr;
    cudaStream_t stream=nullptr;
    void* workspace=nullptr;
    unsigned short* castBuffer=nullptr;
    DeviceScale* controller=nullptr;
    size_t castElements=0,limit=cap,required=0;
    int fallback=0;
    int format=fp32,eligible=0,total=0;
    const char* (WINAPI* error)(Status)=nullptr;
    Create create=nullptr,newTensor=nullptr,newFilter=nullptr,newConv=nullptr;
    Destroy destroy=nullptr,delTensor=nullptr,delFilter=nullptr,delConv=nullptr;
    Status (WINAPI* setStream)(Handle,cudaStream_t)=nullptr;
    Set4 setTensor=nullptr,setFilter=nullptr;
    SetConv setConv=nullptr;
    SetInt setGroups=nullptr,setMath=nullptr;
    Size fwdSize=nullptr,dxSize=nullptr,dwSize=nullptr;
    Exec fwd=nullptr,dx=nullptr,dw=nullptr;
    Api()=default;
    Api(const Api&)=delete;
    Api& operator=(const Api&)=delete;
    ~Api() {
        if(castBuffer)cudaFree(castBuffer);
        if(workspace)cudaFree(workspace);
        if(handle)destroy(handle);
        if(library)FreeLibrary(library);
    }
    template<class F> void link(F& fn,const char* name) {
        fn=reinterpret_cast<F>(GetProcAddress(library,name));
        if(!fn)throw std::runtime_error(std::string("Missing cuDNN 9 function: ")+name);
    }
    void check(Status rc,const char* where) const {
        if(rc)throw std::runtime_error(std::string(where)+": "+error(rc)+" ("+std::to_string(rc)+")");
    }
    void init(cudaStream_t s) {
        stream=s;
        library=LoadLibraryW(L"cudnn64_9.dll");
        if(!library)throw std::runtime_error("Cannot load cudnn64_9.dll (Win32 "+std::to_string(GetLastError())+")");
        link(error,"cudnnGetErrorString");
        link(create,"cudnnCreate");link(destroy,"cudnnDestroy");
        link(setStream,"cudnnSetStream");
        link(newTensor,"cudnnCreateTensorDescriptor");link(delTensor,"cudnnDestroyTensorDescriptor");
        link(newFilter,"cudnnCreateFilterDescriptor");link(delFilter,"cudnnDestroyFilterDescriptor");
        link(newConv,"cudnnCreateConvolutionDescriptor");link(delConv,"cudnnDestroyConvolutionDescriptor");
        link(setTensor,"cudnnSetTensor4dDescriptor");link(setFilter,"cudnnSetFilter4dDescriptor");
        link(setConv,"cudnnSetConvolution2dDescriptor");link(setGroups,"cudnnSetConvolutionGroupCount");
        link(setMath,"cudnnSetConvolutionMathType");
        link(fwdSize,"cudnnGetConvolutionForwardWorkspaceSize");
        link(dxSize,"cudnnGetConvolutionBackwardDataWorkspaceSize");
        link(dwSize,"cudnnGetConvolutionBackwardFilterWorkspaceSize");
        link(fwd,"cudnnConvolutionForward");link(dx,"cudnnConvolutionBackwardData");
        link(dw,"cudnnConvolutionBackwardFilter");
        check(create(&handle),"cudnnCreate");
        check(setStream(handle,s),"cudnnSetStream");
    }
};

// Convolution inputs and outputs are narrow. Accumulate in FP32, then return
// to FP32 for skip paths, bias, normalization, reductions and AdamW.
template<class Scalar>
static __global__ void narrow(const float* src,Scalar* dst,int count,float scale,DeviceScale* ctrl) {
    int i=blockIdx.x*256+threadIdx.x;
    bool bad=false;
    if(i<count){
        auto value=Scalar(src[i]*(ctrl?ctrl->factor:scale));
        dst[i]=value;
        bad=!isfinite(float(value));
    }
    if(ctrl && __any_sync(0xffffffff,bad) && !(i&31))atomicOr(&ctrl->bad,1);
}
template<class Scalar>
static __global__ void widen(const Scalar* src,float* dst,int count,float scale,bool add,DeviceScale* ctrl) {
    int i=blockIdx.x*256+threadIdx.x;
    bool bad=false;
    if(i<count){
        float value=(add?dst[i]:0.f)+float(src[i])*(ctrl?1.f/ctrl->factor:scale);
        dst[i]=value;
        bad=!isfinite(value);
    }
    if(ctrl && __any_sync(0xffffffff,bad) && !(i&31))atomicOr(&ctrl->bad,1);
}

// Bias is separate so transpose and ordinary convolutions use identical
// semantics. The fixed reduction tree needs no atomic updates.
static __global__ void addBias(float* y,const float* bias,int size,int channels,int hw) {
    int i=int(blockIdx.x)*256+threadIdx.x;
    if(i<size)y[i]=__fadd_rn(y[i],bias[(i/hw)%channels]);
}
static __global__ void biasGrad(const float* gy,float* gb,int count,int channels,int hw) {
    __shared__ float sums[256];
    const int tid=threadIdx.x,c=blockIdx.x;
    float sum=0.f;
    for(int j=tid;j<count;j+=256) {
        const int r=j/hw;
        sum=__fadd_rn(sum,gy[(r*channels+c)*hw+j%hw]);
    }
    sums[tid]=sum;
    __syncthreads();
    for(int step=128;step;step>>=1) {
        if(tid<step)sums[tid]=__fadd_rn(sums[tid],sums[tid+step]);
        __syncthreads();
    }
    if(!tid)gb[c]=__fadd_rn(gb[c],sums[0]);
}

struct Call {
    Desc a=nullptr,b=nullptr,c=nullptr;
    Exec exec=nullptr;
    const char* name=nullptr;
    int algo=1;
    std::size_t bytes=0;
};
struct Plan {
    std::shared_ptr<Api> api;
    Desc x=nullptr,y=nullptr,w=nullptr,conv=nullptr;
    Call forward,data,filter;
    int type=fp32;
    size_t xspan=0,wspan=0;
    explicit Plan(const std::shared_ptr<Api>& a):api(a){}
    Plan(const Plan&)=delete;
    Plan& operator=(const Plan&)=delete;
    ~Plan() {
        if(conv)api->delConv(conv);
        if(w)api->delFilter(w);
        if(y)api->delTensor(y);
        if(x)api->delTensor(x);
    }
    void prepare(Call& op,Desc first,Desc second,Desc result,Exec exec,Size size,const char* name) {
        op.a=first;op.b=second;op.c=result;op.exec=exec;op.name=name;
        // Algorithm 1 is deterministic for NCHW FMA. The lower-workspace
        // alternative 0 can be nondeterministic in the two gradient APIs.
        for(int id:{1,0}) {
            std::size_t bytes=0;
            auto rc=size(api->handle,first,second,conv,result,id,&bytes);
            if(rc && !id)api->check(rc,name);
            if(rc || bytes>api->limit)continue;
            op.algo=id;op.bytes=bytes;
            api->required=std::max(api->required,bytes);
            api->fallback+=(id==0);
            return;
        }
        throw std::runtime_error(std::string(name)+" exceeds configured workspace");
    }
    // Describe the underlying ordinary cross-correlation even for a transposed
    // layer. The transposed forward operation is its adjoint (backward data).
    void init(T in,T weight,T out,int stride,int pad,int dilation,int groups,
              bool wantForward,bool wantData,bool wantFilter,bool mixed) {
        auto& d=*api;
        ++d.total;
        if(mixed){
            ++d.eligible;
            type=d.format;
            auto aligned=[](size_t n){return (n+127)&~size_t(127);};
            xspan=aligned(in->size());
            wspan=aligned(weight->size());
            d.castElements=std::max(d.castElements,xspan+wspan+aligned(out->size()));
        }
        d.check(d.newTensor(&x),"Create x");d.check(d.newTensor(&y),"Create y");
        d.check(d.newFilter(&w),"Create filter");d.check(d.newConv(&conv),"Create convolution");
        d.check(d.setTensor(x,nchw,type,in->n,in->c,in->h,in->w),"Set x");
        d.check(d.setTensor(y,nchw,type,out->n,out->c,out->h,out->w),"Set y");
        d.check(d.setFilter(w,type,nchw,weight->n,weight->c,weight->h,1),"Set filter");
        d.check(d.setConv(conv,pad,0,stride,1,dilation,1,crossCorrelation,fp32),"Set convolution");
        d.check(d.setGroups(conv,groups),"Set groups");
        d.check(d.setMath(conv,mixed?tensorOpMath:fmaMath),"Set convolution math");
        if(wantForward)prepare(forward,x,w,y,d.fwd,d.fwdSize,"cudnnConvolutionForward");
        if(wantData)prepare(data,w,y,x,d.dx,d.dxSize,"cudnnConvolutionBackwardData");
        if(wantFilter)prepare(filter,x,y,w,d.dw,d.dwSize,"cudnnConvolutionBackwardFilter");
    }
    void run(const Call& op,const void* a,const void* b,void* c,float beta) const {
        const float one=1.f;
        api->check(op.exec(api->handle,&one,op.a,a,op.b,b,conv,op.algo,api->workspace,
                           op.bytes,&beta,op.c,c),op.name);
    }
    // A single scratch region is shared by all layers on the same stream.
    // x and y swap roles for a transpose convolution. The input slot used
    // for dX is available again after the FP32 gradient has been accumulated.
    template<class Scalar,bool Back>
    void execute(T in,T weight,T out,bool transpose,bool dx,bool dw,void* saved) const {
        auto s=api->stream;
        auto base=reinterpret_cast<Scalar*>(api->castBuffer);
        auto wbuf=base+xspan;
        auto xbuf=transpose?wbuf+wspan:base;
        auto ybuf=transpose?base:wbuf+wspan;
        auto packed=saved?static_cast<Scalar*>(saved):xbuf;
        auto pack=[&](const float* from,Scalar* to,int n,float scale=1.f,DeviceScale* ctrl=nullptr){
            narrow<<<blocks(n),256,0,s>>>(from,to,n,scale,ctrl);
        };
        auto unpack=[&](const Scalar* from,float* to,int n,float scale){
            widen<<<blocks(n),256,0,s>>>(from,to,n,scale,Back,Back?api->controller:nullptr);
        };
        if(!Back){
            pack(in->x,packed,in->size());
            pack(weight->x,wbuf,weight->size());
            if(transpose)run(data,wbuf,packed,ybuf,0.f);
            else run(forward,packed,wbuf,ybuf,0.f);
            unpack(ybuf,out->x,out->size(),1.f);
        }else if(dx||dw){
            const float scale=type==fp16?float(fp16Scale):1.f;
            pack(out->g,ybuf,out->size(),scale,api->controller);
            if(dx){
                pack(weight->x,wbuf,weight->size());
                if(transpose)run(forward,ybuf,wbuf,xbuf,0.f);
                else run(data,wbuf,ybuf,xbuf,0.f);
                unpack(xbuf,in->g,in->size(),1.f/scale);
            }
            if(dw){
                if(!saved)pack(in->x,packed,in->size());
                run(filter,transpose?ybuf:packed,transpose?packed:ybuf,wbuf,0.f);
                unpack(wbuf,weight->g,weight->size(),1.f/scale);
            }
        }
        cudaCheck(cudaGetLastError(),"Mixed convolution conversion");
    }
};
inline bool valid(int n,int c,int h,int w) {
    return n>0 && c>0 && h>0 && w>0 && n<=(INT_MAX-255)/c/h/w;
}
} // namespace train_conv

struct ConvBackend {
    std::shared_ptr<train_conv::Api> api;
    explicit ConvBackend(cudaStream_t s,int dtype=0):api(std::make_shared<train_conv::Api>()){api->init(s);api->format=dtype;}
    void reserve(){
        // Plans execute on one stream. Allocate their maximum, once before capture.
        if(api->required)cu(cudaMalloc(&api->workspace,api->required));
        if(api->castElements)cu(cudaMalloc(&api->castBuffer,api->castElements*2));
    }
    ConvBackend(const ConvBackend&)=delete;
    ConvBackend& operator=(const ConvBackend&)=delete;
    T conv(Tape& graph,T x,T weight,T bias,int stride,int pad,int dilation,int groups,
           bool transpose,bool train,bool mixed) {
        using namespace train_conv;
        if(!x || !weight || stride<1 || dilation<1 || pad<0 || groups<1 ||
           !valid(x->n,x->c,x->h,x->w) || !valid(weight->n,weight->c,weight->h,weight->w) ||
           weight->w!=1 || weight->n%groups ||
           (transpose?x->c!=weight->n:x->c!=std::int64_t(weight->c)*groups))
            throw std::runtime_error("Invalid Kx1 convolution shape or parameters");
        const std::int64_t c=transpose?std::int64_t(weight->c)*groups:weight->n;
        const std::int64_t span=std::int64_t(weight->h-1)*dilation+1;
        const std::int64_t n=x->h+std::int64_t(2)*pad-span;
        const std::int64_t h=transpose?std::int64_t(x->h-1)*stride-std::int64_t(2)*pad+span:
            (n<0?0:n/stride+1);
        if(h<1 || h>INT_MAX || c>INT_MAX || !valid(x->n,int(c),int(h),x->w) ||
           (bias && (!valid(bias->n,bias->c,bias->h,bias->w) || bias->size()!=c)))
            throw std::runtime_error("Invalid convolution output or bias shape");
        const bool dx=x->g!=nullptr,dw=train && weight->g,db=train && bias && bias->g;
        T y=graph.make(x->n,int(c),int(h),x->w,dx||dw||db);
        auto plan=std::make_shared<Plan>(api);
        plan->init(transpose?y:x,weight,transpose?x:y,stride,pad,dilation,groups,
                   !transpose||dx,transpose||dx,dw,mixed);
        void* saved=(graph.planning&&mixed&&dw)?graph.cache((x->size()+1)/2):nullptr;
        const auto stream=api->stream;
        graph.op([=]{
            if(plan->type==fp16)plan->execute<__half,false>(x,weight,y,transpose,dx,dw,saved);
            else if(plan->type==bf16)plan->execute<__nv_bfloat16,false>(x,weight,y,transpose,dx,dw,saved);
            else if(transpose)plan->run(plan->data,weight->x,x->x,y->x,0.f);
            else plan->run(plan->forward,x->x,weight->x,y->x,0.f);
            if(bias) {
                addBias<<<(y->size()+255)/256,256,0,stream>>>(y->x,bias->x,y->size(),y->c,y->h*y->w);
                cudaCheck(cudaGetLastError(),"Convolution bias");
            }
        },[=]{
            if(plan->type==fp16)plan->execute<__half,true>(x,weight,y,transpose,dx,dw,saved);
            else if(plan->type==bf16)plan->execute<__nv_bfloat16,true>(x,weight,y,transpose,dx,dw,saved);
            else if(dx) {
                if(transpose)plan->run(plan->forward,y->g,weight->x,x->g,1.f);
                else plan->run(plan->data,weight->x,y->g,x->g,1.f);
            }
            if(dw&&!mixed)plan->run(plan->filter,transpose?y->g:x->x,transpose?x->x:y->g,weight->g,1.f);
            if(db) {
                biasGrad<<<y->c,256,0,stream>>>(y->g,bias->g,y->n*y->h*y->w,y->c,y->h*y->w);
                cudaCheck(cudaGetLastError(),"Convolution bias gradient");
            }
        });
        return y;
    }
};
