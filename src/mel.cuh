#pragma once
#include <cublas_v2.h>
#include <climits>
namespace mel {
constexpr int N=2048,H=480,K=1025,B=36,P=784;
// B counts frames per clip. Grid y selects a clip so neither reflection
// nor the adjoint overlap-add can reach into a neighbouring waveform.
__global__ void windowing(const float* x,const float* w,float* buf){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=N*B)return;
    int pos=(i/N)*H+i%N-P;
    if(pos<0)pos=-pos;
    if(pos>=B*H)pos=B*H*2-2-pos;
    buf[blockIdx.y*(N*B)+i]=x[blockIdx.y*(H*B)+pos]*w[i%N];
}
__global__ void overlap(float* dx,const float* buf,const float* w){
    int t=blockIdx.x*256+threadIdx.x;
    if(t>=H*B)return;
    buf+=blockIdx.y*(N*B);
    dx+=blockIdx.y*(H*B);
    float sum=0;
    for(int k=0;k<3;k++){
        int p=(k==0?t:k==1?-t:2*H*B-2-t)+P;
        if((k==1&&!t)||(k==2&&t==B*H-1)||p<0||p>=(B-1)*H+N)continue;
        for(int b=max(0,(p-N+H)/H);b<=min(B-1,p/H);b++){
            int j=p-b*H;
            sum+=buf[b*N+j]*w[j];
        }
    }
    dx[t]+=sum;
}
__global__ void magnitude(const float2* freq,float* mag){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=K*B)return;
    i+=blockIdx.y*(K*B);
    float2 c=freq[i];
    mag[i]=sqrtf(c.x*c.x+c.y*c.y+2e-7f);
}
__global__ void complex_grad(float2* freq,const float* mag,const float* grad){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=K*B)return;
    i+=blockIdx.y*(K*B);
    float2 c=freq[i];
    // C2R mirrors the inner bins, while the one-sided loss counts them once.
    float k=(i%K==0||i%K==K-1?1.f:.5f)*grad[i]/mag[i];
    freq[i]=make_float2(c.x*k,c.y*k);
}
__global__ void logmag(const float* x,float* out){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=128*B)return;
    i+=blockIdx.y*(128*B);
    out[i]=logf(fmaxf(x[i],2e-6f));
}
__global__ void dlog(float* x,const float* g){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=128*B)return;
    i+=blockIdx.y*(128*B);
    x[i]=x[i]>=2e-6f?g[i]/x[i]:0.f;
}
// Reuse the same read-only filterbank for every clip. Use the pointer-array
// GEMM API instead of a zero stride in the strided-batch API.
static __global__ void tables(float** list,float* mag,float* bank,float* m,float* grad,int count){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count)return;
    list[i]=mag+i*(K*B);
    list[count+i]=bank;
    list[2*count+i]=m+i*(128*B);
    list[3*count+i]=grad+i*(K*B);
}
struct Mel {
    cufftHandle fw=0,bw=0;
    cublasHandle_t blas=nullptr;
    cudaStream_t s;
    const int batch;
    static void fft(cufftResult r){require(!r,"cuFFT error "+std::to_string(int(r)));}
    static void mm(cublasStatus_t r){require(!r,"cuBLAS error "+std::to_string(int(r)));}
    explicit Mel(cudaStream_t stream,int count=1):s(stream),batch(count){
        require(batch>=1 && batch<=INT_MAX/(2*K*B),"invalid mel batch size");
        try {
            fft(cufftPlan1d(&fw,N,CUFFT_R2C,B*batch));fft(cufftSetStream(fw,s));
            fft(cufftPlan1d(&bw,N,CUFFT_C2R,B*batch));fft(cufftSetStream(bw,s));
            mm(cublasCreate(&blas));mm(cublasSetStream(blas,s));
            mm(cublasSetMathMode(blas,CUBLAS_DEFAULT_MATH));
        } catch(...) { release();throw; }
    }
    Mel(const Mel&)=delete;
    Mel& operator=(const Mel&)=delete;
    void release(){if(fw)cufftDestroy(fw);if(bw)cufftDestroy(bw);if(blas)cublasDestroy(blas);}
    ~Mel(){release();}
    T build(Tape& a,T wave){
        require(wave && wave->n==batch && wave->c==1 && wave->h==B*H && wave->w==1,
                "mel expects [batch,1,17280,1]");
        auto win=a.input("window"),basis=a.input("basis");
        require(win->size()==N && basis->size()==128*K,"expected a single mel basis and window");
        auto window=win->x,bank=basis->x;
        T y=a.make(batch,128,B,1,wave->g!=nullptr);
        const int frames=B*batch;
        float *buf=a.vals.take(N*frames),*mag=a.vals.take(K*frames),
              *grad=a.vals.take(K*frames),*m=a.vals.take(128*frames);
        float2* f=reinterpret_cast<float2*>(a.vals.take(2*K*frames));
        float** list=nullptr;
        if(batch>1){
            list=reinterpret_cast<float**>(a.vals.take(4*batch*sizeof(float*)/sizeof(float)));
            tables<<<blocks(batch),256,0,s>>>(list,mag,bank,m,grad,batch);
            cu(cudaGetLastError());
        }
        const dim3 timeGrid(blocks(N*B),batch),freqGrid(blocks(K*B),batch),
                   melGrid(blocks(128*B),batch),waveGrid(blocks(H*B),batch);
        float one=1,zero=0;
        a.op([=]{
            windowing<<<timeGrid,256,0,s>>>(wave->x,window,buf);
            fft(cufftExecR2C(fw,buf,f));
            magnitude<<<freqGrid,256,0,s>>>(f,mag);
            if(batch==1)mm(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,B,128,K,&one,mag,K,bank,K,&zero,m,B));
            else mm(cublasSgemmBatched(blas,CUBLAS_OP_T,CUBLAS_OP_N,B,128,K,
                                       &one,list,K,list+batch,K,&zero,list+2*batch,B,batch));
            logmag<<<melGrid,256,0,s>>>(m,y->x);
        },[=]{
            if(!wave->g)return;
            dlog<<<melGrid,256,0,s>>>(m,y->g);
            if(batch==1)mm(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_T,K,B,128,&one,bank,K,m,B,&zero,grad,K));
            else mm(cublasSgemmBatched(blas,CUBLAS_OP_N,CUBLAS_OP_T,K,B,128,
                                       &one,list+batch,K,list+2*batch,B,&zero,list+3*batch,K,batch));
            complex_grad<<<freqGrid,256,0,s>>>(f,mag,grad);
            fft(cufftExecC2R(bw,f,buf));
            overlap<<<waveGrid,256,0,s>>>(wave->g,buf,window);
        });
        return y;
    }
};
}
