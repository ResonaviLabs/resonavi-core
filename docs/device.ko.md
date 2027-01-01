# CUDA 연산 사이에서 GPU 버퍼 재사용하기

[English](device.md) · **한국어** · [SDK 설치](../README.ko.md) · [C API](../include/device_api.h)

입력이 이미 GPU에 있거나 중간 결과를 시스템 메모리로 가져오지 않고 다음 연산에 연결하려면 장치 세션을 사용합니다. 프리뷰 3에서는 FP32 행렬곱과 활성화 함수 여섯 가지의 순전파와 역전파를 지원합니다. 1차원 합성곱과 AdamW, RVC 학습 예제는 기존 인터페이스를 유지합니다.

## 행렬곱과 SiLU 연결

`resonavi::Device` 객체를 한 번 만들고 서로 다른 GPU 배열 네 개를 함수에 전달합니다. 결과는 `a`에 남습니다. 크기는 float 원소 개수입니다. [전체 예제](../tests/device.cu)에서 할당, 전송, 기울기 계산과 기존 스트림 연결을 확인할 수 있습니다.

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

- 기본 생성자는 전용 비차단 스트림을 만듭니다. 입력 계산이 끝난 뒤 연산을 제출합니다. 직접 생성한 CUDA 스트림을 함께 쓰려면 `resonavi::Device device(stream)`을 사용합니다. 세션을 닫을 때까지 해당 스트림을 유지합니다. 다른 스트림과는 이벤트로 순서를 맞춥니다.
- 같은 CUDA 장치와 컨텍스트를 유지합니다. float 단위로 정렬된 연속 `cudaMalloc` 메모리를 사용합니다. 출력 영역은 같은 호출의 다른 배열과 겹치면 안 됩니다. 라이브러리는 장치, 할당 범위와 중복 여부를 검사합니다. 실제로 사용하는 부분 배열의 크기와 값이 유한한지는 호출자가 확인합니다. 설정과 배열 설명 구조체는 호스트에 둡니다.
- 스트림을 그래프로 캡처하거나 한 세션을 동시에 여러 곳에서 사용하지 않습니다. 연산은 비동기로 진행합니다. 제출이 실패해도 동기화까지 메모리를 유지합니다. 동기화 시 오류를 확인하고 실패한 결과를 폐기합니다. 세션 종료 시 작업 완료를 기다리며 호출자의 배열과 스트림은 유지합니다.
- C에서는 `rvt_device_open_v1`으로 세션을 열고 `rvt_device_matmul_v1`과 `rvt_device_activation_v1`으로 연산을 제출합니다. `rvt_device_sync_v1`으로 완료를 확인하고 `rvt_device_close_v1`으로 닫습니다. 매번 반환값이 0인지 확인합니다.

## 전송 비용 측정

SDK 압축을 푼 디렉터리에서 다음 명령을 실행합니다. 소스에서 빌드한 경우 `bin`을 `build`로 바꿉니다.

```bat
bin\device_test.exe
bin\device_test.exe --benchmark
```

Windows x64, Core i5-12600K, RTX 5070 Ti, 드라이버 621.01, CUDA 12.8 환경에서 측정했습니다. 한 번에 `X[M,K] × W[K,N]` 행렬곱과 SiLU 순전파를 차례로 실행합니다. 경로마다 10회 예열하고 실행 순서를 바꿔 가며 120회씩 측정했습니다. 매회 동기화가 끝날 때까지 시간을 쟀습니다. CSV로 마이크로초 단위 시간과 최대 절대 오차를 출력합니다.

| M × N × K | 경로 | 중앙값 µs | p95 µs |
|---|---|---:|---:|
| 62 × 192 × 768 | host | 859.15 | 1054.90 |
| 62 × 192 × 768 | session_copy | 109.10 | 136.70 |
| 62 × 192 × 768 | resident | **23.55** | 37.70 |
| 256 × 512 × 512 | host | 2019.60 | 2841.30 |
| 256 × 512 × 512 | session_copy | 259.50 | 515.50 |
| 256 × 512 × 512 | resident | **31.50** | 70.80 |

- **host**는 기존 동기식 API입니다. 유한값 검사, 연산 자원 생성, 메모리 할당과 전송, 중간 행렬의 CPU 왕복을 포함합니다.
- **session_copy**는 스트림과 cuBLAS 핸들, GPU 배열을 재사용합니다. 일반 호스트 배열에서 **입력 X와 가중치 W를 매번 함께 전송**하고 최종 결과를 가져옵니다. 중간 행렬은 GPU에 둡니다.
- **resident**도 같은 세션과 배열을 씁니다. 입력과 가중치는 미리 GPU에 올리고 결과도 GPU에 둡니다. 오차 확인용 전송은 측정 시간에서 제외합니다.

전송 비용을 비교하려면 아래 두 경로를 비교합니다. 버퍼를 GPU에 유지했을 때 중앙값은 각각 **78.4%, 87.9%** 줄었습니다. 두 GPU 경로 모두 이번 입력에서 기존 API 출력 대비 최대 절대 오차는 0이었습니다. 이미 가중치를 재사용하거나 매번 CPU에서 결과를 읽는 프로그램에서는 개선 폭이 달라집니다. 위 수치는 두 연산에 한정합니다. [RVC 학습](core-bench.ko.md)과 [실시간 음성 변환](https://github.com/ResonaviLabs/voice-studio-native/blob/v0.1.0-preview.6/docs/CUDA_SHARED.ko.md)은 별도로 측정했습니다.
