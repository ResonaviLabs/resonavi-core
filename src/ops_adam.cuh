#pragma once
// Include after data.cuh and TrainingStream in the library translation unit.
#include "adam_api.h"
#include <cstring>
#include <memory>

struct RvtAdamV1 {
    int device;
    uint32_t count, completed = 0;
    TrainingStream stream;
    float *x = nullptr, *grad = nullptr, *m = nullptr, *v = nullptr;
    Rate* rate = nullptr;
    RvtAdamV1(int ordinal, uint32_t n) : device(ordinal), count(n) {}
    RvtAdamV1(const RvtAdamV1&) = delete;
    RvtAdamV1& operator=(const RvtAdamV1&) = delete;
    size_t bytes() const { return sizeof(float) * size_t(count); }
    ~RvtAdamV1() {
        if (rate) cudaFree(rate);
        if (x) cudaFree(x);
    }
};

namespace rvt_adam {
struct Device {
    int saved;
    bool switched;
    explicit Device(int owner) {
        cu(cudaGetDevice(&saved));
        switched = saved != owner;
        if (switched) cu(cudaSetDevice(owner));
    }
    ~Device() { if (switched) cudaSetDevice(saved); }
};

template<class Function>
int invoke(char* err, uint32_t len, Function fn) noexcept {
    auto fail = [&](const char* text) {
        if (err && len) {
            size_t n = std::min(std::strlen(text), size_t(len) - 1);
            std::memcpy(err, text, n);
            err[n] = 0;
        }
        return 1;
    };
    try {
        if (err && len) err[0] = 0;
        fn();
        return 0;
    } catch (const std::exception& e) { return fail(e.what()); }
    catch (...) { return fail("unknown AdamW failure"); }
}

inline void validate(const float* p, uint32_t n, bool gradient) {
    require(p && n && n <= uint32_t(INT32_MAX - 255), "invalid AdamW array or count");
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) throw std::runtime_error("nonfinite AdamW input");
        if (gradient && std::fabs(p[i]) > 1.e19f)
            throw std::runtime_error("gradient too large for FP32 AdamW moment");
    }
}
} // namespace rvt_adam

extern "C" RVT_API int rvt_adam_create_v1(const float* weights, uint32_t count,
                                          RvtAdamV1** out, char* error, uint32_t len) {
    return rvt_adam::invoke(error, len, [&] {
        require(out != nullptr, "missing AdamW handle slot");
        *out = nullptr;
        rvt_adam::validate(weights, count, false);
        int device;
        cu(cudaGetDevice(&device));
        std::unique_ptr<RvtAdamV1> h(new RvtAdamV1(device, count));
        auto s = h->stream.value;
        cu(cudaMalloc(&h->x, h->bytes() * 4));
        h->grad = h->x + count;
        h->m = h->grad + count;
        h->v = h->m + count;
        cu(cudaMalloc(&h->rate, sizeof(Rate)));
        cu(cudaMemsetAsync(h->m, 0, h->bytes() * 2, s));
        cu(cudaMemsetAsync(h->rate, 0, sizeof(Rate), s));
        cu(cudaMemcpyAsync(h->x, weights, h->bytes(), cudaMemcpyHostToDevice, s));
        cu(cudaStreamSynchronize(s));
        *out = h.release();
    });
}

extern "C" RVT_API int rvt_adam_step_v1(RvtAdamV1* h, const float* gradients,
                                        uint32_t count, double lr, char* error, uint32_t len) {
    return rvt_adam::invoke(error, len, [&] {
        require(h && count == h->count, "AdamW gradient count mismatch or null handle");
        require(std::isfinite(lr) && lr > 0 && lr <= 1., "invalid AdamW learning rate");
        require(h->completed < INT32_MAX, "AdamW step limit reached");
        rvt_adam::validate(gradients, count, true);
        rvt_adam::Device guard(h->device);
        auto s = h->stream.value;
        cu(cudaMemcpyAsync(h->grad, gradients, h->bytes(), cudaMemcpyHostToDevice, s));
        adamRate<<<1, 1, 0, s>>>(h->rate, lr);
        cu(cudaGetLastError());
        adamStep<<<blocks(int(count)), 256, 0, s>>>(h->x, h->grad, h->m, h->v,
                                                    int(count), h->rate, float(1. - lr * .01));
        cu(cudaGetLastError());
        cu(cudaStreamSynchronize(s));
        ++h->completed;
    });
}

extern "C" RVT_API int rvt_adam_read_v1(RvtAdamV1* h, float* weights, float* m,
                                        float* v, uint32_t count, uint32_t* step,
                                        char* error, uint32_t len) {
    return rvt_adam::invoke(error, len, [&] {
        require(h && weights && count == h->count, "invalid AdamW read buffer or count");
        rvt_adam::Device guard(h->device);
        auto s = h->stream.value;
        cu(cudaMemcpyAsync(weights, h->x, h->bytes(), cudaMemcpyDeviceToHost, s));
        if (m) cu(cudaMemcpyAsync(m, h->m, h->bytes(), cudaMemcpyDeviceToHost, s));
        if (v) cu(cudaMemcpyAsync(v, h->v, h->bytes(), cudaMemcpyDeviceToHost, s));
        cu(cudaStreamSynchronize(s));
        if (step) *step = h->completed;
    });
}

extern "C" RVT_API int rvt_adam_destroy_v1(RvtAdamV1** state, char* error, uint32_t len) {
    return rvt_adam::invoke(error, len, [&] {
        require(state != nullptr, "missing AdamW handle slot");
        if (!*state) return;
        rvt_adam::Device guard((*state)->device);
        delete *state;
        *state = nullptr;
    });
}
