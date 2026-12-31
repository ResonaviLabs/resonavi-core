#pragma once
#include "train_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RvtAdamV1 RvtAdamV1;

/* Blocking AdamW calls. Return 0 on success, 1 on failure. An optional
   diagnostic buffer of nonzero size receives a NUL-terminated string.
   All float arrays reside on the host, have count elements and remain owned
   by the caller. Serialize use of each handle, including destruction.

   Creation copies initial weights onto the calling thread's current CUDA
   device. The handle owns a private stream and persistent FP32 optimizer state.
   Count must be in [1, INT32_MAX-255]. Use a fresh output slot. */
RVT_API int rvt_adam_create_v1(const float* weights, uint32_t count,
                               RvtAdamV1** out, char* error, uint32_t error_bytes);

/* beta1=.8, beta2=.99, epsilon=1e-9, decoupled weight decay=.01.
   lr in (0,1]. Nonfinite gradients and magnitudes above 1e19 (FP32 second
   moment overflow risk) are rejected before changing any optimizer state.
   Recreate the handle after a CUDA execution failure. */
RVT_API int rvt_adam_step_v1(RvtAdamV1* state, const float* gradients,
                             uint32_t count, double lr, char* error, uint32_t error_bytes);

/* Weights are required. Both uncorrected moments and the completed step
   count are optional. Supply separate buffers for the requested outputs. */
RVT_API int rvt_adam_read_v1(RvtAdamV1* state, float* weights, float* first_moment,
                             float* second_moment, uint32_t count, uint32_t* step,
                             char* error, uint32_t error_bytes);

/* On success *state is NULL. Passing a slot containing NULL is harmless. */
RVT_API int rvt_adam_destroy_v1(RvtAdamV1** state, char* error, uint32_t error_bytes);

#ifdef __cplusplus
}
#endif
