#pragma once
#include "train_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Blocking FP32 operations on the caller's current CUDA device.
   All buffers are caller-owned contiguous host arrays. Output buffers
   must not overlap each other. Sizes are float element counts, with a
   maximum of INT32_MAX - 255 per tensor. The calls return zero on success,
   or one on error and a NUL-terminated diagnostic if a buffer was supplied.
   Discard outputs after any error. */

typedef struct RvtMatmulV1 {
    int32_t m, n, k, transpose_x, transpose_w;
} RvtMatmulV1;

typedef struct RvtMatmulBuffersV1 {
    const float *x, *w, *dy;
    float *y, *dx, *dw;
    uint64_t x_count, w_count, y_count;
} RvtMatmulBuffersV1;

/* Row-major y[m,n] = op(x)[m,k] @ op(w)[k,n].
   Flags are 0 or 1. If set, store the corresponding matrix transposed,
   i.e. x[k,m] or w[n,k]. Gradients dx and dw use the stored layouts.
   For forward only, set dy, dx and dw to NULL. Supply dy with dx, dw or
   both for backward. Counts cover each array AND its matching gradient. */
RVT_API int rvt_matmul_v1(const RvtMatmulV1* config, const RvtMatmulBuffersV1* buffers,
                          char* error, uint32_t error_bytes);

enum {
    RVT_ACT_RELU = 0, RVT_ACT_LEAKY_RELU = 1, RVT_ACT_GELU = 2,
    RVT_ACT_SILU = 3, RVT_ACT_TANH = 4, RVT_ACT_SIGMOID = 5
};

/* Apply an activation elementwise. All non-null arrays hold count floats.
   For forward only, set dy and dx to NULL. Otherwise dx = dy * f'(x).
   slope is the finite negative-side multiplier of LeakyReLU, ignored for
   other activations. At zero, ReLU and LeakyReLU use the left derivative.
   GELU uses the normal CDF. SiLU is x * sigmoid(x). */
RVT_API int rvt_activation_v1(int32_t kind, float slope, uint32_t count,
                              const float* x, const float* dy, float* y, float* dx,
                              char* error, uint32_t error_bytes);

#ifdef __cplusplus
}
#endif
