// Standalone SDK example and tests. No recordings, training data or model files.
#include "device_api.h"
#include "resonavi.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using Vec=std::vector<float>;
char error[512];
void ok(bool v,const char* why){if(!v)throw std::runtime_error(why);}
void cudaOk(cudaError_t e){ok(e==cudaSuccess,cudaGetErrorString(e));}
void api(int rc){ok(!rc,error);}
void reject(int rc){ok(rc&&error[0],"expected a diagnostic");}
struct Stream {
    cudaStream_t s=nullptr;
    Stream(){cudaOk(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~Stream(){cudaStreamDestroy(s);}
    Stream(const Stream&)=delete;
};
struct Buffer {
    float* p=nullptr;
    explicit Buffer(size_t count){cudaOk(cudaMalloc(&p,count*sizeof(float)));}
    ~Buffer(){cudaFree(p);}
    Buffer(const Buffer&)=delete;
    void put(const Vec& v,cudaStream_t s){
        cudaOk(cudaMemcpyAsync(p,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice,s));
    }
    void get(Vec& v,cudaStream_t s){
        cudaOk(cudaMemcpyAsync(v.data(),p,v.size()*sizeof(float),cudaMemcpyDeviceToHost,s));
    }
};
Vec input(int n,int seed){
    Vec a(n);
    for(int i=0;i<n;i++)a[i]=float((i*37+seed)%103-51)/256.f;
    return a;
}
double compare(const Vec& a,const Vec& b){
    double peak=0;
    for(size_t i=0;i<a.size();i++){
        const double diff=std::abs(double(a[i])-b[i]);
        ok(std::isfinite(diff)&&diff<=1.e-5*(1+std::abs(a[i])),"device output mismatch");
        peak=std::max(peak,diff);
    }
    return peak;
}
void regression(){
    Stream st;
    auto x=input(15,1),w=input(20,2),dy=input(12,3);
    Vec y(12),dx(15),dw(20),a(12),b(15),c(20);
    Buffer X(15),W(20),D(12),Y(12),DX(15),DW(20);
    RvtMatmulBuffersV1 host{x.data(),w.data(),dy.data(),y.data(),dx.data(),dw.data(),15,20,12};
    RvtMatmulBuffersV1 gpu{X.p,W.p,D.p,Y.p,DX.p,DW.p,15,20,12};
    RvtDeviceV1* ctx=nullptr;
    api(rvt_device_open_v1(st.s,&ctx,error,sizeof error));
    RvtMatmulV1 cfg{3,4,5,0,0};
    auto run=[&]{return rvt_device_matmul_v1(ctx,&cfg,&gpu,error,sizeof error);};
    for(int i=0;i<4;i++){
        cfg.transpose_x=i&1;cfg.transpose_w=i>>1;
        api(rvt_matmul_v1(&cfg,&host,error,sizeof error));
        X.put(x,st.s);W.put(w,st.s);D.put(dy,st.s);
        api(run());
        Y.get(a,st.s);DX.get(b,st.s);DW.get(c,st.s);
        api(rvt_device_sync_v1(ctx,error,sizeof error));
        compare(y,a);compare(dx,b);compare(dw,c);
    }
    dx.resize(12);b.resize(12);
    for(int kind=0;kind<=5;kind++){
        api(rvt_activation_v1(kind,.2f,12,x.data(),dy.data(),y.data(),dx.data(),error,sizeof error));
        api(rvt_device_activation_v1(ctx,kind,.2f,12,X.p,D.p,Y.p,DX.p,error,sizeof error));
        Y.get(a,st.s);
        cudaOk(cudaMemcpyAsync(b.data(),DX.p,12*sizeof(float),cudaMemcpyDeviceToHost,st.s));
        api(rvt_device_sync_v1(ctx,error,sizeof error));
        compare(y,a);compare(dx,b);
    }
    cfg.m=-1;reject(run());cfg.m=3;
    gpu.x_count=14;reject(run());gpu.x_count=15;
    cfg.transpose_x=2;reject(run());cfg.transpose_x=1;
    gpu.y=DX.p+1;reject(run());gpu.y=Y.p;
    gpu.x=x.data();reject(run());gpu.x=X.p;
    gpu.dy=nullptr;reject(run());gpu.dy=D.p;
    reject(rvt_device_activation_v1(ctx,1,.1f,12,X.p,nullptr,X.p+1,nullptr,error,sizeof error));
    reject(rvt_device_activation_v1(ctx,1,.1f,1000000,X.p+14,nullptr,Y.p,nullptr,error,sizeof error));
    api(run());
    api(rvt_device_close_v1(ctx,error,sizeof error));
    cudaOk(cudaStreamQuery(st.s));
    {
        resonavi::Device device;
        device.matmul(cfg,gpu);
        device.activation(0,0,12,Y.p,nullptr,DX.p,nullptr);
        device.sync();
    }
    cudaOk(cudaGetLastError());
    std::puts("PASS: transposes, gradients, activations, range, ownership and stream ordering");
}

void benchmark(int m,int n,int k){
    Stream st;
    auto x=input(m*k,11),w=input(k*n,5);
    Vec y(m*n),a(m*n),out(m*n),ref(m*n);
    Buffer X(x.size()),W(w.size()),Y(y.size()),A(y.size());
    RvtMatmulV1 cfg{m,n,k,0,0};
    RvtMatmulBuffersV1 host{x.data(),w.data(),nullptr,y.data(),nullptr,nullptr,x.size(),w.size(),y.size()};
    RvtMatmulBuffersV1 gpu{X.p,W.p,nullptr,Y.p,nullptr,nullptr,x.size(),w.size(),y.size()};
    resonavi::Device device(st.s);
    X.put(x,st.s);W.put(w,st.s);device.sync();
    // Same FP32 matmul followed by SiLU. The host API validates finite
    // values and creates resources per call. Both GPU cases reuse a session.
    auto execute=[&](int route){
        if(route==0){
            api(rvt_matmul_v1(&cfg,&host,error,sizeof error));
            api(rvt_activation_v1(RVT_ACT_SILU,0,int(y.size()),y.data(),nullptr,ref.data(),nullptr,error,sizeof error));
        }else{
            if(route==1){X.put(x,st.s);W.put(w,st.s);}
            device.matmul(cfg,gpu);
            device.activation(RVT_ACT_SILU,0,int(y.size()),Y.p,nullptr,A.p,nullptr);
            if(route==1)A.get(out,st.s);
            device.sync();
        }
    };
    for(int i=0;i<10;i++)for(int j=0;j<3;j++)execute(j);
    std::array<std::vector<double>,3> us;
    for(auto& times:us)times.reserve(120);
    for(int i=0;i<120;i++)for(int j=0;j<3;j++){
        const int route=(i+j)%3;
        auto start=std::chrono::steady_clock::now();
        execute(route);
        auto dt=std::chrono::steady_clock::now()-start;
        us[route].push_back(std::chrono::duration<double,std::micro>(dt).count());
    }
    const double copied=compare(ref,out);
    cudaOk(cudaMemsetAsync(Y.p,0xff,y.size()*sizeof(float),st.s));
    cudaOk(cudaMemsetAsync(A.p,0xff,y.size()*sizeof(float),st.s));
    execute(2);A.get(a,st.s);device.sync();
    const double resident=compare(ref,a);
    const char* routes[]={"host","session_copy","resident"};
    for(int i=0;i<3;i++){
        auto& t=us[i];std::sort(t.begin(),t.end());
        std::printf("%d,%d,%d,%s,%.3f,%.3f,%.9g\n",m,n,k,routes[i],(t[59]+t[60])*.5,t[113],
                    i==2?resident:i==1?copied:0.);
    }
}
}
int main(int argc,char** argv)try{
    if(argc==1)regression();
    else if(argc==2&&!std::strcmp(argv[1],"--benchmark")){
        std::puts("M,N,K,route,p50_us,p95_us,max_error");
        benchmark(62,192,768);
        benchmark(256,512,512);
    }else throw std::runtime_error("device_test [--benchmark]");
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
