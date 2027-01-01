#pragma once
// Header-only C++17 convenience interface to the native C ABI.
// Host pointers stay valid for the duration of the synchronous call.
#include "train_api.h"
#include "ops_api.h"
#include "adam_api.h"
#include "tensor.hpp"
#include "device_api.h"
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
#include <limits>
#include <utility>

namespace resonavi {
inline RvtResultV1 train(const std::string& workspace,const std::vector<std::string>& options){
    if(options.size()>64)throw std::invalid_argument("Too many options");
    std::vector<const char*> args;
    for(const auto& arg:options)args.push_back(arg.c_str());
    RvtResultV1 result{};
    char error[512]{};
    if(rvt_train_v1(workspace.c_str(),static_cast<int>(args.size()),args.data(),&result,error,sizeof(error)))
        throw std::runtime_error(error);
    return result;
}
inline RvtConvShapeV1 shape(const RvtConv1dV1& config){
    char error[512]{};
    RvtConvShapeV1 result{};
    if(rvt_conv1d_shape_v1(&config,&result,error,sizeof(error)))throw std::runtime_error(error);
    return result;
}
inline void conv1d(const RvtConv1dV1& config,const RvtConvBuffersV1& buffers){
    char error[512]{};
    if(rvt_conv1d_v1(&config,&buffers,error,sizeof(error)))throw std::runtime_error(error);
}
// GPU pointers are borrowed until the stream finishes. Call sync() to
// surface asynchronous errors before consuming results on another stream.
class Device {
    RvtDeviceV1* session_ = nullptr;
public:
    explicit Device(void* borrowedStream = nullptr) {
        char error[512]{};
        if (rvt_device_open_v1(borrowedStream, &session_, error, sizeof(error)))
            throw std::runtime_error(error);
    }
    ~Device() { if (session_) rvt_device_close_v1(session_, nullptr, 0); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& rhs) noexcept : session_(std::exchange(rhs.session_, nullptr)) {}
    void matmul(const RvtMatmulV1& config, const RvtMatmulBuffersV1& buffers) {
        char error[512]{};
        if (rvt_device_matmul_v1(session_, &config, &buffers, error, sizeof(error)))
            throw std::runtime_error(error);
    }
    void activation(int32_t kind, float slope, uint32_t count,
                    const float* x, const float* dy, float* y, float* dx) {
        char error[512]{};
        if (rvt_device_activation_v1(session_, kind, slope, count, x, dy, y, dx, error, sizeof(error)))
            throw std::runtime_error(error);
    }
    void sync() {
        char error[512]{};
        if (rvt_device_sync_v1(session_, error, sizeof(error)))
            throw std::runtime_error(error);
    }
};
class AdamW {
    RvtAdamV1* state_=nullptr;
    uint32_t count_=0;
public:
    explicit AdamW(const std::vector<float>& weights) {
        if(weights.empty()||weights.size()>static_cast<size_t>((std::numeric_limits<int32_t>::max)()-255))
            throw std::invalid_argument("Invalid weight count");
        count_=static_cast<uint32_t>(weights.size());
        char error[512]{};
        if(rvt_adam_create_v1(weights.data(),count_,&state_,error,sizeof(error)))
            throw std::runtime_error(error);
    }
    ~AdamW(){if(state_)rvt_adam_destroy_v1(&state_,nullptr,0);}
    AdamW(const AdamW&)=delete;
    AdamW& operator=(const AdamW&)=delete;
    AdamW(AdamW&& rhs)noexcept:state_(std::exchange(rhs.state_,nullptr)),count_(std::exchange(rhs.count_,0)){}
    void step(const std::vector<float>& gradient,double lr=0.00005){
        if(gradient.size()!=count_)throw std::invalid_argument("Gradient size mismatch");
        char error[512]{};
        if(rvt_adam_step_v1(state_,gradient.data(),count_,lr,error,sizeof(error)))
            throw std::runtime_error(error);
    }
    std::vector<float> weights(uint32_t* steps=nullptr)const{
        std::vector<float> v(count_);
        char error[512]{};
        if(rvt_adam_read_v1(state_,v.data(),nullptr,nullptr,count_,steps,error,sizeof(error)))
            throw std::runtime_error(error);
        return v;
    }
};
}
