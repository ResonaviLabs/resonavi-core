#pragma once
// Include after TrainingStream, Tape and ConvBackend in the DLL translation unit.
#include "ops_api.h"
#include <cstring>

namespace rvt_conv_api {
template<class F>
int guard(char* error,uint32_t len,F fn) noexcept {
    auto fail=[&](const char* s){
        if(error&&len){
            size_t n=std::min(size_t(len-1),std::strlen(s));
            std::memcpy(error,s,n);
            error[n]=0;
        }
        return 1;
    };
    if(error&&len)*error=0;
    try{fn();return 0;}
    catch(const std::exception& e){return fail(e.what());}
    catch(...){return fail("unknown native convolution error");}
}
inline uint64_t count(int n,int c,int h){
    require(n<=268435456/c/h,"tensor exceeds the Tape element limit");
    return uint64_t(n)*c*h;
}
inline RvtConvShapeV1 shape(const RvtConv1dV1& a){
    require(a.batch>0&&a.in_channels>0&&a.length>0&&a.out_channels>0&&a.kernel>0,
            "expected positive input, output and kernel sizes");
    require(a.stride>0&&a.padding>=0&&a.dilation>0&&a.groups>0&&
            a.in_channels%a.groups==0&&a.out_channels%a.groups==0,
            "invalid stride, padding, dilation or groups");
    require((a.transpose==0||a.transpose==1)&&a.precision>=0&&a.precision<=2,
            "invalid transpose or precision");
    int64_t span=(a.kernel-1LL)*a.dilation+1;
    int64_t padded=a.length+2LL*a.padding;
    int64_t h=a.transpose?(a.length-1LL)*a.stride+span-2LL*a.padding:
              (padded<span?0:(padded-span)/a.stride+1);
    require(span<=INT_MAX&&h>0&&h<=INT_MAX&&
            (a.transpose?h+2LL*a.padding:padded)<=INT_MAX,"invalid convolution extent");
    bool eligible=a.groups==1&&a.in_channels%8==0&&a.out_channels%8==0;
    return {int(h),eligible?a.precision:0,count(a.batch,a.in_channels,a.length),
            count(a.out_channels,a.in_channels/a.groups,a.kernel),
            uint64_t(a.out_channels),count(a.batch,a.out_channels,int(h))};
}
inline void check(const float* p,uint64_t count,const char* message){
    if(p)for(uint64_t i=0;i<count;++i)if(!std::isfinite(p[i]))throw std::runtime_error(message);
}
inline void run(const RvtConv1dV1& a,const RvtConvBuffersV1& b){
    auto d=shape(a);
    require(b.x&&b.weight&&b.y,"x, weight and y are required");
    require(b.x_count>=d.x_count&&b.w_count>=d.w_count&&b.y_count>=d.y_count&&
            (!b.bias||b.b_count>=d.b_count),"insufficient convolution buffer capacity");
    require((b.dy!=nullptr)==bool(b.dx||b.dw||b.db),"supply dy with at least one gradient output");
    require(!b.db||b.bias,"db requires bias");
    check(b.x,d.x_count,"nonfinite x");check(b.weight,d.w_count,"nonfinite weight");
    check(b.bias,d.b_count,"nonfinite bias");check(b.dy,d.y_count,"nonfinite dy");

    TrainingStream stream;
    auto s=stream.value;
    ConvBackend backend(s,d.actual_precision==RVT_CONV_FP16?train_conv::fp16:
                          d.actual_precision==RVT_CONV_BF16?train_conv::bf16:train_conv::fp32);
    Tape tape(s,backend,a.batch);
    T x=tape.make(a.batch,a.in_channels,a.length,1,b.dx!=nullptr);
    T w=tape.make(a.transpose?a.in_channels:a.out_channels,
                  (a.transpose?a.out_channels:a.in_channels)/a.groups,a.kernel,1,b.dw!=nullptr);
    T bias=b.bias?tape.make(1,a.out_channels,1,1,b.db!=nullptr):nullptr;
    T y=backend.conv(tape,x,w,bias,a.stride,a.padding,a.dilation,a.groups,
                     a.transpose!=0,b.dw||b.db,d.actual_precision!=0);
    require(y->h==d.output_length,"backend shape mismatch");
    backend.reserve();
    auto upload=[&](float* to,const float* from,uint64_t n){
        cu(cudaMemcpyAsync(to,from,n*sizeof(float),cudaMemcpyHostToDevice,s));
    };
    auto readback=[&](float* to,const float* from,uint64_t n){
        cu(cudaMemcpyAsync(to,from,n*sizeof(float),cudaMemcpyDeviceToHost,s));
    };
    upload(x->x,b.x,d.x_count);upload(w->x,b.weight,d.w_count);
    if(bias)upload(bias->x,b.bias,d.b_count);
    if(b.dy){tape.grads.clear(s);upload(y->g,b.dy,d.y_count);}
    tape.fwd(0,tape.mark());
    if(b.dy)tape.bwd(0,tape.mark());
    readback(b.y,y->x,d.y_count);
    if(b.dx)readback(b.dx,x->g,d.x_count);
    if(b.dw)readback(b.dw,w->g,d.w_count);
    if(b.db)readback(b.db,bias->g,d.b_count);
    cu(cudaStreamSynchronize(s));
    check(b.y,d.y_count,"nonfinite y");check(b.dx,d.x_count,"nonfinite dx");
    check(b.dw,d.w_count,"nonfinite dw");check(b.db,d.b_count,"nonfinite db");
}
} // namespace rvt_conv_api

extern "C" RVT_API int rvt_conv1d_shape_v1(const RvtConv1dV1* config,RvtConvShapeV1* out,
                                          char* error,uint32_t len){
    return rvt_conv_api::guard(error,len,[&]{
        require(config&&out,"expected config and shape output");
        *out=rvt_conv_api::shape(*config);
    });
}
extern "C" RVT_API int rvt_conv1d_v1(const RvtConv1dV1* config,const RvtConvBuffersV1* buffers,
                                    char* error,uint32_t len){
    return rvt_conv_api::guard(error,len,[&]{
        require(config&&buffers,"expected config and buffers");
        rvt_conv_api::run(*config,*buffers);
    });
}
