# Resonavi Core

**English** · [한국어](README.ko.md)

Build CUDA pipelines in C11 or C++17 on Windows x64. Resonavi Core provides tensor operations, AdamW and an experimental RVC training example. You can run the examples without installing Python or PyTorch.

**Preview 3** adds [direct GPU buffers and benchmarks](docs/device.md) for FP32 matrix products, activations and their gradients. Compare [training speed and GPU memory with PyTorch](docs/core-bench.md) in a separate set of earlier experiments.

For microphone input, RVC `.pth` loading and real-time voice output, see [Voice Studio Native](https://github.com/ResonaviLabs/voice-studio-native). Its inference engine is separate from this SDK.

[Download the Windows SDK](https://github.com/ResonaviLabs/resonavi-core/releases/tag/v0.1.0-preview.3) · [C headers](include/) · [Training notes](docs/training.md) · [Tests](tests/)

## Run a matrix product and its gradients

```cpp
#include <resonavi.hpp>
#include <iostream>

int main() {
    auto r = resonavi::matmul({1, 1, 2, 0, 1}, {1, 2}, {3, 4}, {1});
    std::cout << r.y.at(0) << '\n';  // 11
    return r.dx.at(0) == 3 && r.dw.at(1) == 2 ? 0 : 1;
}
```

The example computes a dot product with an upstream derivative of 1. The last two configuration fields transpose the left and right arrays respectively. The [C11 example](examples/dot.c) performs the same operation.

## Use the SDK

Install a compatible NVIDIA driver, CUDA 12.x runtime with cuBLAS 12 and cuFFT 11, and cuDNN 9 for convolutions and training. Put the corresponding DLL directories on `PATH`. The SDK does not bundle NVIDIA components. The tested configuration was Windows x64, an RTX 5070 Ti, CUDA Toolkit 12.8 and cuDNN 9. Other cards and configurations have not been verified.

Place `resonavi_core.dll` next to your executable, add `include` to your header search path and link `resonavi_core.lib`. In an x64 Native Tools prompt at the extracted SDK root, run the following commands.

```bat
cl /nologo /std:c11 /O2 /Iinclude examples\dot.c lib\resonavi_core.lib /Fe:bin\dot.exe
bin\dot.exe
```

## Interfaces

| Operation | C header | Details |
|---|---|---|
| CUDA session | [device_api.h](include/device_api.h) | Reuse a stream and cuBLAS handle with caller-owned GPU arrays |
| Matrix multiply | [tensor_api.h](include/tensor_api.h) | Row-major FP32, either operand transposed, optional gradients |
| Activations | [tensor_api.h](include/tensor_api.h) | ReLU, LeakyReLU, GELU, SiLU, tanh and sigmoid, forward and backward |
| Conv1d | [ops_api.h](include/ops_api.h) | Standard, grouped and transposed convolution, optional bias, input and parameter gradients, FP32 and eligible FP16/BF16 |
| AdamW | [adam_api.h](include/adam_api.h) | Persistent FP32 weights and moments on the device, fixed optimizer coefficients |
| Training | [train_api.h](include/train_api.h) | Fixed RVC v2 48 kHz F0 experiment with accumulation, activation checkpointing, shared temporary buffers and resume |
| C++ | [resonavi.hpp](include/resonavi.hpp) | Convenience functions, exceptions and resource management for Device and AdamW |

The original functions take contiguous host arrays and finish synchronously. The new `rvt_device_*` functions queue operations on a CUDA stream. Call `rvt_device_sync_v1` before consuming the results on the host. Sizes are element counts. Check C return codes and discard the outputs of failed calls. C++ wrappers throw exceptions. The host tensor calls allocate resources and transfer arrays across the host/device boundary. The training loop maintains a separate GPU-resident tape. There is no general graph builder, unrestricted automatic differentiation, CPU backend or Python model loader.

## Build and test from source

Use Visual Studio 2022 with the x64 C++ tools and CUDA Toolkit 12.8. Run from the repository root in an x64 developer prompt. The default build includes SM 80 and 120 code and compute 80 PTX. Set `RVT_ARCH`, for example `sm_86`, to target one architecture.

```bat
build.cmd
test.cmd
build\device_test.exe --benchmark
```

The test creates a new synthetic workspace under `build`, checks the C and C++ interfaces, then compares two successive training runs. Each run of the test script leaves its workspace in place. The optional [accumulation check](tests/verify_accumulation.py) uses Python 3.10+ and its standard library. It requires a few GiB of temporary disk space.

```bat
python -B tests\verify_accumulation.py
```

Only use trusted local workspaces. No weights, recordings, real training data or complete voice application are included. The public training example generates its own tensors.

## License

[MIT](LICENSE). Retain the copyright and permission notices when redistributing copies or substantial portions. See [third-party acknowledgements](NOTICE.md).
