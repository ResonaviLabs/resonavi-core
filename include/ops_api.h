#pragma once
#include "train_api.h"
#ifdef __cplusplus
extern "C" {
#endif

enum { RVT_CONV_FP32=0, RVT_CONV_FP16=1, RVT_CONV_BF16=2 };
typedef struct RvtConv1dV1 {
    int32_t batch,in_channels,length,out_channels,kernel;
    int32_t stride,padding,dilation,groups,transpose,precision;
} RvtConv1dV1;
typedef struct RvtConvShapeV1 {
    int32_t output_length,actual_precision;
    uint64_t x_count,w_count,b_count,y_count;
} RvtConvShapeV1;
typedef struct RvtConvBuffersV1 {
    const float *x,*weight,*bias,*dy;
    float *y,*dx,*dw,*db;
    uint64_t x_count,w_count,b_count,y_count;
} RvtConvBuffersV1;

/* Shape query is CPU-only. Padding is symmetric, output padding is zero.
   Transpose is 0 or 1. Mixed precision falls back to FP32 for groups != 1
   or channel counts not divisible by 8. Hardware support is checked at run time.
   All sizes are counts of float elements, including for mixed precision. */
RVT_API int rvt_conv1d_shape_v1(const RvtConv1dV1* config,RvtConvShapeV1* out,
                               char* error,uint32_t error_bytes);
/* Blocking CUDA call. Caller owns contiguous host arrays and retains them
   through return. x and y use [batch,channel,time]. Ordinary cross-correlation
   uses weight [out,in/groups,kernel], transpose uses [in,out/groups,kernel].
   Optional bias is [out]. For forward only leave all gradient pointers NULL.
   Supply dy and any subset of dx,dw,db for backward. db requires bias.
   Counts give minimum available capacity of BOTH data and corresponding
   gradient arrays. Write buffers must not overlap. Outputs are overwritten.
   Both functions return 0 on success, 1 on error with a terminated diagnostic
   if error and error_bytes are supplied. Discard outputs on failure. */
RVT_API int rvt_conv1d_v1(const RvtConv1dV1* config,const RvtConvBuffersV1* buffers,
                         char* error,uint32_t error_bytes);
#ifdef __cplusplus
}
#endif
