#pragma once
// CUDA implementation of the model-independent tensor API. Include in one .cu.
#include "tensor_api.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace rvt_tensor {
inline void check(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}
inline void cudaCall(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void blasCall(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(int(status)));
}
template<class Fn>
int invoke(char* error, uint32_t len, Fn fn) noexcept {
    auto fail = [&](const char* msg) {
        if (error && len) {
            size_t n = std::strlen(msg);
            if (n >= len) n = len - 1;
            std::memcpy(error, msg, n);
            error[n] = 0;
        }
        return 1;
    };
    if (error && len) *error = 0;
    try { fn(); return 0; }
    catch (const std::exception& e) { return fail(e.what()); }
    catch (...) { return fail("unknown CUDA tensor error"); }
}
inline void finiteArray(const float* data, size_t n) {
    if (!data) return;
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(data[i])) throw std::runtime_error("nonfinite tensor value");
}

// Synchronous calls create per-call resources. Device sessions reuse the
// stream and cuBLAS handle and never allocate a staging arena.
struct Work {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    float* arena = nullptr;
    bool owns;
    explicit Work(cudaStream_t borrowed = nullptr) : stream(borrowed), owns(!borrowed) {
        if (owns) cudaCall(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
    ~Work() {
        if (stream) cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        if (arena) cudaFree(arena);
        if (owns && stream) cudaStreamDestroy(stream);
    }
    void allocate(size_t n) { cudaCall(cudaMalloc(&arena, n*sizeof(float))); }
    void enableBlas() {
        blasCall(cublasCreate(&handle));
        blasCall(cublasSetStream(handle, stream));
        blasCall(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    }
    void put(float* device, const float* host, size_t n) {
        cudaCall(cudaMemcpyAsync(device, host, n*sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    void get(float* host, const float* device, size_t n) {
        cudaCall(cudaMemcpyAsync(host, device, n*sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    // cuBLAS sees contiguous row-major storage as the column-major transpose.
    // (op(A) op(B))^T = op(B)^T op(A)^T, so reverse operands and dimensions.
    void mm(int m, int n, int k, const float* a, bool ta, const float* b, bool tb, float* c) {
        const float one = 1.f, zero = 0.f;
        blasCall(cublasSgemm(handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                          ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k,
                          &one, b, tb ? k : n, a, ta ? m : k, &zero, c, n));
    }
};

struct MatrixSize { size_t x, w, y; };
inline MatrixSize validateMatrix(const RvtMatmulV1& c, const RvtMatmulBuffersV1& b) {
    const int m = c.m, n = c.n, k = c.k;
    check(m > 0 && n > 0 && k > 0 && uint32_t(c.transpose_x) <= 1 && uint32_t(c.transpose_w) <= 1,
          "invalid matrix dimensions or transpose flags");
    const size_t nx = size_t(m)*k, nw = size_t(k)*n, ny = size_t(m)*n;
    constexpr size_t limit = INT32_MAX - 255;
    check(nx <= limit && nw <= limit && ny <= limit, "matrix extent exceeds limit");
    check(b.x && b.w && b.y && b.x_count >= nx && b.w_count >= nw && b.y_count >= ny,
          "missing or undersized matrix buffer");
    check(bool(b.dy) == bool(b.dx || b.dw), "supply dy together with dx or dw");
    return {nx, nw, ny};
}

// Both interfaces execute the same arithmetic on device addresses.
inline void enqueueMatrix(Work& r, const RvtMatmulV1& c,
                          const float* x, const float* w, const float* dy,
                          float* y, float* dx, float* dw) {
    const int m = c.m, n = c.n, k = c.k;
    const bool tx = c.transpose_x != 0, tw = c.transpose_w != 0;
    r.mm(m, n, k, x, tx, w, tw, y);
    if (dx) {
        if (tx) r.mm(k, m, n, w, tw, dy, true, dx);
        else    r.mm(m, k, n, dy, false, w, !tw, dx);
    }
    if (dw) {
        if (tw) r.mm(n, k, m, dy, true, x, tx, dw);
        else    r.mm(k, n, m, x, !tx, dy, false, dw);
    }
}

inline void matmul(const RvtMatmulV1& c, const RvtMatmulBuffersV1& b) {
    const auto [nx, nw, ny] = validateMatrix(c, b);
    finiteArray(b.x, nx); finiteArray(b.w, nw); finiteArray(b.dy, ny);
    Work r;
    r.enableBlas();
    r.allocate(nx + nw + ny + (b.dy ? ny : 0) + (b.dx ? nx : 0) + (b.dw ? nw : 0));
    float *x = r.arena, *w = x + nx, *y = w + nw;
    float *dy = b.dy ? y + ny : nullptr;
    float *dx = b.dx ? dy + ny : nullptr;
    float *dw = b.dw ? dy + ny + (b.dx ? nx : 0) : nullptr;
    r.put(x, b.x, nx); r.put(w, b.w, nw);
    if (dy) r.put(dy, b.dy, ny);
    enqueueMatrix(r, c, x, w, dy, y, dx, dw);
    if (dx) r.get(b.dx, dx, nx);
    if (dw) r.get(b.dw, dw, nw);
    r.get(b.y, y, ny);
    cudaCall(cudaStreamSynchronize(r.stream));
    finiteArray(b.y, ny); finiteArray(b.dx, nx); finiteArray(b.dw, nw);
}

inline void validateActivation(int kind, float slope, uint32_t count,
                               const float* x, const float* dy, float* y, float* dx) {
    check(kind >= RVT_ACT_RELU && kind <= RVT_ACT_SIGMOID, "invalid activation kind");
    check(kind != RVT_ACT_LEAKY_RELU || std::isfinite(slope), "nonfinite LeakyReLU slope");
    check(count && count <= INT32_MAX-255 && x && y && bool(dy) == bool(dx),
          "invalid activation count or buffers");
}

static __global__ void activate(int kind, float slope, int n, const float* x, const float* dy,
                                float* y, float* dx) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = x[i];
    float value, grad;
    if (kind == RVT_ACT_RELU || kind == RVT_ACT_LEAKY_RELU) {
        grad = t > 0.f ? 1.f : (kind == RVT_ACT_RELU ? 0.f : slope);
        value = t * grad;
    } else if (kind == RVT_ACT_GELU) {
        const float cdf = .5f * erfcf(-.7071067811865475f*t);
        value = t * cdf;
        grad = cdf + (.3989422804014327f*t)*expf(-.5f*t*t);
    } else if (kind == RVT_ACT_TANH) {
        value = tanhf(t);
        grad = 1.f - value*value;
    } else {
        const float e = expf(-fabsf(t));
        const float s = (t < 0 ? e : 1.f) / (1.f + e);
        const float ds = s * (1.f - s);
        value = kind == RVT_ACT_SILU ? t*s : s;
        grad = kind == RVT_ACT_SILU ? s + t*ds : ds;
    }
    y[i] = value;
    if (dx) dx[i] = dy[i]*grad;
}
} // namespace rvt_tensor

extern "C" RVT_API int rvt_matmul_v1(const RvtMatmulV1* config, const RvtMatmulBuffersV1* buffers,
                                      char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        rvt_tensor::check(config && buffers, "missing matmul config or buffers");
        rvt_tensor::matmul(*config, *buffers);
    });
}

extern "C" RVT_API int rvt_activation_v1(int32_t kind, float slope, uint32_t count,
                                          const float* x, const float* dy, float* y, float* dx,
                                          char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        using namespace rvt_tensor;
        validateActivation(kind, slope, count, x, dy, y, dx);
        finiteArray(x, count); finiteArray(dy, count);
        Work r;
        const size_t n = count;
        r.allocate(n * (dy ? 4 : 2));
        float *in = r.arena, *out = in + n;
        float *dout = dy ? out + n : nullptr, *din = dy ? dout + n : nullptr;
        r.put(in, x, n);
        if (dy) r.put(dout, dy, n);
        activate<<<(count+255)/256,256,0,r.stream>>>(kind, slope, int(count), in, dout, out, din);
        cudaCall(cudaGetLastError());
        r.get(y, out, n);
        if (dx) r.get(dx, din, n);
        cudaCall(cudaStreamSynchronize(r.stream));
        finiteArray(y, count); finiteArray(dx, count);
    });
}
