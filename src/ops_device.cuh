#pragma once
// Include after ops_tensor.cuh in the DLL translation unit.
#include "device_api.h"
#include <cuda.h>
#include <memory>

struct RvtDeviceV1 {
    CUcontext context;
    rvt_tensor::Work work;
    RvtDeviceV1(CUcontext ctx, cudaStream_t stream) : context(ctx), work(stream) {}
};

namespace rvt_device {
using rvt_tensor::check;
using rvt_tensor::cudaCall;

inline CUcontext current() {
    CUcontext ctx = nullptr;
    check(cuCtxGetCurrent(&ctx) == CUDA_SUCCESS && ctx, "no active CUDA context");
    return ctx;
}
inline void idleCapture(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    cudaCall(cudaStreamIsCapturing(stream, &status));
    check(status == cudaStreamCaptureStatusNone, "device operations require an uncaptured stream");
}
inline rvt_tensor::Work& work(RvtDeviceV1* s) {
    check(s, "missing device session");
    check(s->context == current(), "session belongs to a different CUDA context");
    idleCapture(s->work.stream);
    return s->work;
}

// Validate the live allocation on every submission. No pointer metadata is
// cached across calls, since the caller may free and reuse an address.
struct Views {
    struct Span { CUdeviceptr begin, end; };
    Span spans[6]{};
    int used = 0;
    int device;
    Views() { cudaCall(cudaGetDevice(&device)); }
    void add(const float* ptr, size_t count, bool output = false) {
        if (!ptr) return;
        const auto begin = reinterpret_cast<CUdeviceptr>(ptr);
        check(begin % alignof(float) == 0, "misaligned device pointer");
        cudaPointerAttributes attr{};
        cudaCall(cudaPointerGetAttributes(&attr, ptr));
        check(attr.type == cudaMemoryTypeDevice && attr.devicePointer == ptr,
              "expected CUDA device memory");
        check(attr.device == device, "buffer belongs to a different device");
        CUdeviceptr base = 0;
        size_t available = 0;
        const size_t bytes = count * sizeof(float);
        check(cuMemGetAddressRange(&base, &available, begin) == CUDA_SUCCESS &&
              begin >= base && bytes <= available && begin - base <= available - bytes,
              "buffer outside CUDA allocation");
        const auto end = begin + bytes;
        // All read-only views are added before any outputs.
        if (output) {
            for (int i = 0; i < used; ++i)
                check(end <= spans[i].begin || begin >= spans[i].end, "overlapping device output");
        }
        spans[used++] = {begin, end};
    }
};
} // namespace rvt_device

extern "C" RVT_API int rvt_device_open_v1(void* stream, RvtDeviceV1** out,
                                           char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        using namespace rvt_device;
        check(out, "missing device session slot");
        *out = nullptr;
        const auto borrowed = static_cast<cudaStream_t>(stream);
        check(borrowed != cudaStreamLegacy && borrowed != cudaStreamPerThread,
              "supply an explicitly created CUDA stream or NULL");
        // Initialize the current device before querying the driver context.
        cudaCall(cudaFree(nullptr));
        const auto ctx = current();
        if (borrowed) {
            CUcontext owner = nullptr;
            check(cuStreamGetCtx(borrowed, &owner) == CUDA_SUCCESS && owner == ctx,
                  "stream belongs to a different CUDA context");
            idleCapture(borrowed);
        }
        auto s = std::make_unique<RvtDeviceV1>(ctx, borrowed);
        s->work.enableBlas();
        *out = s.release();
    });
}

extern "C" RVT_API int rvt_device_matmul_v1(RvtDeviceV1* s, const RvtMatmulV1* config,
                                             const RvtMatmulBuffersV1* buffers,
                                             char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        using namespace rvt_device;
        check(config && buffers, "missing matmul config or buffers");
        auto& r = work(s);
        const auto& b = *buffers;
        const auto shape = rvt_tensor::validateMatrix(*config, b);
        Views v;
        v.add(b.x, shape.x);
        v.add(b.w, shape.w);
        v.add(b.dy, shape.y);
        v.add(b.y, shape.y, true);
        v.add(b.dx, shape.x, true);
        v.add(b.dw, shape.w, true);
        rvt_tensor::enqueueMatrix(r, *config, b.x, b.w, b.dy, b.y, b.dx, b.dw);
    });
}

extern "C" RVT_API int rvt_device_activation_v1(RvtDeviceV1* s, int32_t kind,
                                                 float slope, uint32_t count,
                                                 const float* x, const float* dy,
                                                 float* y, float* dx, char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        using namespace rvt_device;
        auto& r = work(s);
        rvt_tensor::validateActivation(kind, slope, count, x, dy, y, dx);
        Views v;
        v.add(x, count);
        v.add(dy, count);
        v.add(y, count, true);
        v.add(dx, count, true);
        rvt_tensor::activate<<<(count+255)/256,256,0,r.stream>>>(kind, slope, int(count), x, dy, y, dx);
        cudaCall(cudaGetLastError());
    });
}

extern "C" RVT_API int rvt_device_sync_v1(RvtDeviceV1* s, char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        rvt_tensor::cudaCall(cudaStreamSynchronize(rvt_device::work(s).stream));
    });
}

extern "C" RVT_API int rvt_device_close_v1(RvtDeviceV1* s, char* error, uint32_t len) {
    return rvt_tensor::invoke(error, len, [&] {
        rvt_tensor::check(s, "missing device session");
        std::unique_ptr<RvtDeviceV1> session(s);
        rvt_tensor::cudaCall(cudaStreamSynchronize(s->work.stream));
    });
}
