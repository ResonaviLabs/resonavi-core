#pragma once
// FP16 convolution-local gradient scaling. Only the incoming convolution
// derivative is scaled. The FP32 master gradients have already been unscaled
// by the time they reach AdamW. One state is shared by the two optimizers.
struct DeviceScale {
    float factor;
    int bad;
};
namespace train_scale {
__global__ void validate(DeviceScale* ctrl,const float* grad,int count,const float* a,
                         const float* b,const float* c,const float* d) {
    int i=blockIdx.x*256+threadIdx.x;
    // Avoid writing invalid Adam second moments from a finite but huge g.
    bool bad=i<count && (!isfinite(grad[i]) || fabsf(grad[i])>1.e19f);
    if(!i && (!isfinite(*a)||(b&&(!isfinite(*b)||!isfinite(*c)||!isfinite(*d)
                    ||!isfinite(*a+*b+*c+*d)))))bad=true;
    if(__any_sync(0xffffffff,bad) && !(threadIdx.x&31))atomicOr(&ctrl->bad,2);
}

struct State {
    cudaStream_t s;
    DeviceScale* gpu=nullptr;
    DeviceScale cpu{1.f,0};
    int start,factor,interval,good=0,retries=0,dRetries=0,gRetries=0,growths=0;
    bool dynamic;
    State(cudaStream_t stream,bool enabled,bool fp16,int initial,int every):
        s(stream),start(initial),factor(initial),interval(every),dynamic(enabled&&fp16) {
        if(enabled)cu(cudaMalloc(&gpu,sizeof(DeviceScale)));
    }
    State(const State&)=delete;
    ~State(){if(gpu)cudaFree(gpu);}
    void reset(int initial,int streak=0){
        start=factor=initial;
        good=streak;retries=dRetries=gRetries=growths=0;
    }
    void begin(){
        cpu={float(factor),0};
        cu(cudaMemcpyAsync(gpu,&cpu,sizeof(cpu),cudaMemcpyHostToDevice,s));
    }
    void scan(const float* grad,int n,const float* a,const float* b=nullptr,const float* c=nullptr,const float* d=nullptr){
        validate<<<blocks(n),256,0,s>>>(gpu,grad,n,a,b,c,d);
    }
    bool accepted(bool discriminator){
        cu(cudaMemcpyAsync(&cpu,gpu,sizeof(cpu),cudaMemcpyDeviceToHost,s));
        cu(cudaStreamSynchronize(s));
        if(!cpu.bad)return true;
        require(dynamic && factor>1,string("Nonfinite gradient or loss before ")+
                (discriminator?"discriminator":"generator")+" update at scale "+std::to_string(factor));
        factor/=2;good=0;++retries;
        if(discriminator)++dRetries;else ++gRetries;
        return false;
    }
    void complete(bool retried){
        if(!dynamic||retried)return;
        if(++good>=interval){
            if(factor<65536){factor*=2;++growths;}
            good=0;
        }
    }
};

struct Graph {
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t executable=nullptr;
    Graph()=default;
    Graph(const Graph&)=delete;
    ~Graph(){if(executable)cudaGraphExecDestroy(executable);if(graph)cudaGraphDestroy(graph);}
    template<class Fn> void capture(cudaStream_t s,Fn body){
        cu(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        body();
        cu(cudaStreamEndCapture(s,&graph));
        cu(cudaGraphInstantiate(&executable,graph,0));
    }
    template<class Fn> void run(cudaStream_t s,Fn body){
        if(executable)cu(cudaGraphLaunch(executable,s));else body();
    }
};
}
