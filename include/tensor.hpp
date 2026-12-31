#pragma once
#include "tensor_api.h"
#include <stdexcept>
#include <vector>

// Example: y = [1,2] @ [3,4]^T, upstream gradient 1.
// auto m = resonavi::matmul({1,1,2,0,1}, {1,2}, {3,4}, {1});
// auto a = resonavi::activation(RVT_ACT_GELU, m.y, {1});
namespace resonavi {
struct MatmulResult {
    std::vector<float> y, dx, dw;
};

inline MatmulResult matmul(const RvtMatmulV1& c, const std::vector<float>& x,
                           const std::vector<float>& w, const std::vector<float>& dy = {}) {
    if (c.m <= 0 || c.n <= 0 || c.k <= 0 || uint32_t(c.transpose_x) > 1 || uint32_t(c.transpose_w) > 1)
        throw std::invalid_argument("Invalid matrix dimensions or transpose flags");
    const uint64_t ny = uint64_t(c.m)*c.n;
    if (x.size() != uint64_t(c.m)*c.k || w.size() != uint64_t(c.k)*c.n ||
        (!dy.empty() && dy.size() != ny) || ny > INT32_MAX-255 ||
        x.size() > INT32_MAX-255 || w.size() > INT32_MAX-255)
        throw std::invalid_argument("Invalid matrix size");
    MatmulResult r;
    r.y.resize(ny);
    if (!dy.empty()) {
        r.dx.resize(x.size());
        r.dw.resize(w.size());
    }
    RvtMatmulBuffersV1 b{x.data(), w.data(), dy.empty() ? nullptr : dy.data(),
                         r.y.data(), dy.empty() ? nullptr : r.dx.data(),
                         dy.empty() ? nullptr : r.dw.data(), x.size(), w.size(), ny};
    char error[512]{};
    if (rvt_matmul_v1(&c, &b, error, sizeof(error))) throw std::runtime_error(error);
    return r;
}

struct ActivationResult {
    std::vector<float> y, dx;
};

inline ActivationResult activation(int32_t kind, const std::vector<float>& x,
                                   const std::vector<float>& dy = {}, float slope = .01f) {
    if (x.empty() || x.size() > INT32_MAX-255 || (!dy.empty() && dy.size() != x.size()))
        throw std::invalid_argument("Invalid activation size");
    ActivationResult r;
    r.y.resize(x.size());
    if (!dy.empty()) r.dx.resize(x.size());
    char error[512]{};
    if (rvt_activation_v1(kind, slope, uint32_t(x.size()), x.data(),
                          dy.empty() ? nullptr : dy.data(), r.y.data(),
                          dy.empty() ? nullptr : r.dx.data(), error, sizeof(error)))
        throw std::runtime_error(error);
    return r;
}
} // namespace resonavi
