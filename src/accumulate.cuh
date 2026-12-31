#pragma once
// One reusable device allocation for alternating D/G phases. All additions
// are FP32 after convolution-local unscaling. Rejected attempts are discarded.
namespace micro_batch {
__global__ void add(float* dst,float* current,int n,int part,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float sum=part==0 ? current[i] : dst[i]+current[i];
    if(part+1==count)current[i]=sum/count;
    else dst[i]=sum;
}
__global__ void losses(float* sums,int part,int count,float* a,float* b,float* c,float* d) {
    float* values[]={a,b,c,d};
    int i=threadIdx.x;
    if(i>=4||!values[i])return;
    float sum=part==0 ? *values[i] : sums[i]+*values[i];
    if(part+1==count)*values[i]=sum/count;
    else sums[i]=sum;
}
struct Buffer {
    float *memory=nullptr,*totals=nullptr;
    size_t bytes=0;
    int count;
    cudaStream_t s;
    Buffer(cudaStream_t stream,int k,int capacity):count(k),s(stream) {
        if(count==1)return;
        bytes=(size_t(capacity)+5)*sizeof(float);
        cu(cudaMalloc(&memory,bytes));
        totals=memory+capacity;
    }
    Buffer(const Buffer&)=delete;
    ~Buffer(){if(memory)cudaFree(memory);}
    void merge(Group& group,int part,float* a,float* b=nullptr,float* c=nullptr,float* d=nullptr){
        add<<<blocks(group.count),256,0,s>>>(memory,group.grad,group.count,part,count);
        losses<<<1,4,0,s>>>(totals+(b?1:0),part,count,a,b,c,d);
        cu(cudaGetLastError());
    }
};
}
