# Reuse CUDA buffers across operations

**English** · [한국어](device.ko.md) · [SDK setup](../README.md) · [C API](../include/device_api.h)

Use a device session when your inputs already live on the GPU or when you want to chain operations without passing intermediate arrays through system memory. Preview 3 supports FP32 matrix multiplication and six activations, including gradients. Conv1d, AdamW and the RVC training example keep their existing interfaces.

## Chain a matrix product and SiLU

Create a `resonavi::Device` once. Pass four distinct device arrays to this function. The result stays in `a`. Sizes count floats. The [complete test](../tests/device.cu) includes allocation, transfers, gradients and a borrowed stream.

```cpp
#include <resonavi.hpp>

void project(resonavi::Device& device, const float* x, const float* w,
             float* y, float* a) {
    RvtMatmulV1 shape{62, 192, 768, 0, 0};
    RvtMatmulBuffersV1 buffers{x, w, nullptr, y, nullptr, nullptr,
                               62 * 768, 768 * 192, 62 * 192};
    device.matmul(shape, buffers);
    device.activation(RVT_ACT_SILU, 0.f, 62 * 192, y, nullptr, a, nullptr);
    device.sync();
}
```

- The default constructor creates a private nonblocking stream. Finish producing inputs before submitting work. To share an explicitly created CUDA stream, use `resonavi::Device device(stream)`. Keep that stream alive until the session closes. Coordinate other streams with events.
- Keep the same CUDA device and context. Use contiguous, float-aligned `cudaMalloc` storage. Each output must be disjoint from all other arrays in that call. The library checks device, allocation bounds and overlap. The caller checks logical view sizes and finite values. Configuration and buffer descriptors live on the host.
- Do not capture the stream in a graph or share a session concurrently. Completion is asynchronous. Keep memory valid through synchronization even if submission fails. Check for errors at sync, discard failed results and close the session. Closing waits for queued work and leaves your arrays and borrowed stream intact.
- In C, open with `rvt_device_open_v1`, submit with `rvt_device_matmul_v1` and `rvt_device_activation_v1`, then use `rvt_device_sync_v1` and `rvt_device_close_v1`. Check every return code. Zero means success.

## Measure the transfer cost

From the extracted SDK folder, use the following commands. For a local build, replace `bin` with `build`.

```bat
bin\device_test.exe
bin\device_test.exe --benchmark
```

One Windows x64 machine, Core i5-12600K, RTX 5070 Ti, driver 621.01, CUDA 12.8. Each timed call computes `X[M,K] × W[K,N]` followed by SiLU, forward only. The test rotates the order across 120 calls per route after 10 warm-ups each. Wall time includes synchronization per call. The CSV reports microseconds and maximum absolute output error.

| M × N × K | Route | Median µs | p95 µs |
|---|---|---:|---:|
| 62 × 192 × 768 | host | 859.15 | 1054.90 |
| 62 × 192 × 768 | session_copy | 109.10 | 136.70 |
| 62 × 192 × 768 | resident | **23.55** | 37.70 |
| 256 × 512 × 512 | host | 2019.60 | 2841.30 |
| 256 × 512 × 512 | session_copy | 259.50 | 515.50 |
| 256 × 512 × 512 | resident | **31.50** | 70.80 |

- **host** uses the blocking APIs. It includes validation of finite values, resource creation, allocation, transfers and a round trip for the intermediate matrix.
- **session_copy** reuses the stream, cuBLAS handle and device arrays. Each call uploads **both** X and W from pageable host arrays and downloads the final result. The intermediate matrix stays on the GPU.
- **resident** uses that same session and arrays with X and W already on the GPU. The result stays there. Validation downloads occur outside the timed loop.

The last two routes isolate per-call transfers in this example. Keeping arrays on the GPU cut median time by **78.4%** and **87.9%**, respectively. Both GPU routes matched the host API output with maximum absolute error 0 on these inputs. Applications that already cache weights or need every result on the CPU will see different gains. The test measures two operations. [RVC training](core-bench.md) and [voice conversion](https://github.com/ResonaviLabs/voice-studio-native/blob/v0.1.0-preview.6/docs/CUDA_SHARED.md) have separate measurements.
