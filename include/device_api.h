#pragma once
#include "tensor_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Reusable FP32 session on the caller's current CUDA device and context.
   A NULL stream requests a private nonblocking stream. Otherwise supply a
   live, explicitly created cudaStream_t as void*. The stream remains yours.
   Do not change contexts, capture a graph or access the session concurrently.
   Keep a borrowed stream alive until close returns. */
typedef struct RvtDeviceV1 RvtDeviceV1;
RVT_API int rvt_device_open_v1(void* stream, RvtDeviceV1** out,
                                char* error, uint32_t error_bytes);

/* Asynchronous versions of the operations in tensor_api.h. Config and
   descriptor structs are read from host memory during the call. All array
   pointers refer to caller-owned, contiguous, float-aligned cudaMalloc
   memory on this device. An output may not overlap an input or output of
   the same call. Shapes, counts, gradients and layouts follow tensor_api.h.
   The caller is responsible for logical view sizes and finite values.
   No device values are read back to check for NaNs or infinities.

   Order producers and consumers on the same stream or with CUDA events.
   Keep memory live until completion, including on error: an earlier kernel
   may already be queued. With a private stream, wait for input producers
   before submission and call sync before consuming or reusing the results.
   Return 0 on success or 1 on failure with an optional NUL-terminated
   diagnostic. Discard results on error. */
RVT_API int rvt_device_matmul_v1(RvtDeviceV1* session,
                                  const RvtMatmulV1* config,
                                  const RvtMatmulBuffersV1* buffers,
                                  char* error, uint32_t error_bytes);
RVT_API int rvt_device_activation_v1(RvtDeviceV1* session, int32_t kind,
                                      float slope, uint32_t count,
                                      const float* x, const float* dy,
                                      float* y, float* dx,
                                      char* error, uint32_t error_bytes);

/* Sync waits for the session stream, including caller work on that stream,
   and reports asynchronous CUDA failures. Close also waits, then consumes
   the session even if synchronization failed. It never frees user arrays
   or destroys a borrowed stream. */
RVT_API int rvt_device_sync_v1(RvtDeviceV1* session, char* error, uint32_t error_bytes);
RVT_API int rvt_device_close_v1(RvtDeviceV1* session, char* error, uint32_t error_bytes);

#ifdef __cplusplus
}
#endif
