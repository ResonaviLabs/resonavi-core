# Resonavi Core

[English](README.md) · **한국어**

Windows x64에서 C11과 C++17로 CUDA 연산을 호출하는 실험용 라이브러리입니다. 행렬곱과 합성곱, 활성화 함수, AdamW에는 음성 모델이 필요하지 않습니다. RVC v2 학습 예제를 함께 제공합니다. 실행에 Python과 PyTorch가 필요하지 않습니다.

**프리뷰 3**에서는 FP32 행렬곱, 활성화 함수와 역전파에 GPU 버퍼를 직접 전달할 수 있습니다. [GPU 버퍼 연결 방법과 성능 비교](docs/device.ko.md) 및 [기존 PyTorch 대비 학습 속도와 GPU 메모리 사용량](docs/core-bench.ko.md)을 제공합니다.

마이크 입력과 RVC `.pth` 로딩, 실시간 음성 출력을 포함하는 변환 엔진은 [Voice Studio Native](https://github.com/ResonaviLabs/voice-studio-native)에서 별도로 제공합니다.

[Windows SDK 다운로드](https://github.com/ResonaviLabs/resonavi-core/releases/tag/v0.1.0-preview.3) · [C 헤더](include/) · [학습 방법](docs/training.md) · [검사 코드](tests/)

## C++로 행렬곱과 역전파 실행하기

```cpp
#include <resonavi.hpp>
#include <iostream>

int main() {
    auto r = resonavi::matmul({1, 1, 2, 0, 1}, {1, 2}, {3, 4}, {1});
    std::cout << r.y.at(0) << '\n';
    return r.dx.at(0) == 3 && r.dw.at(1) == 2 ? 0 : 1;
}
```

두 벡터의 내적은 11입니다. 출력 기울기를 1로 두면 두 입력에 대한 기울기는 각각 [3, 4]와 [1, 2]입니다. [C11 예제](examples/dot.c)에서도 같은 값을 확인합니다.

## SDK 사용 방법

호환 NVIDIA 드라이버와 CUDA 12.x 런타임, cuBLAS 12, cuFFT 11을 설치합니다. 합성곱과 학습에는 cuDNN 9도 필요합니다. DLL이 있는 디렉터리를 `PATH`에 추가합니다. NVIDIA 구성 요소는 포함하지 않습니다. Windows x64, RTX 5070 Ti, CUDA Toolkit 12.8, cuDNN 9에서 확인했습니다. 다른 GPU와 플랫폼은 검증하지 않았습니다.

프로젝트의 헤더 검색 경로에 `include`를 추가하고 `resonavi_core.lib`을 링크합니다. 실행 파일 옆에 `resonavi_core.dll`을 둡니다. SDK의 루트 디렉터리에서 x64 개발자 명령 프롬프트로 다음 명령을 실행합니다.

```bat
cl /nologo /std:c11 /O2 /Iinclude examples\dot.c lib\resonavi_core.lib /Fe:bin\dot.exe
bin\dot.exe
```

## 지원 범위

| 기능 | 헤더 | 지원 내용 |
|---|---|---|
| CUDA 세션 | [device_api.h](include/device_api.h) | 호출자가 가진 GPU 버퍼를 직접 전달하며 스트림과 cuBLAS 핸들을 재사용합니다. |
| 행렬곱 | [tensor_api.h](include/tensor_api.h) | 행 우선 FP32, 입력별 전치 및 선택적 역전파 |
| 활성화 함수 | [tensor_api.h](include/tensor_api.h) | ReLU, LeakyReLU, GELU, SiLU, tanh, sigmoid의 순전파와 역전파 |
| 1차원 합성곱 | [ops_api.h](include/ops_api.h) | 일반·그룹·전치 합성곱, 편향과 선택적 역전파, 조건에 따른 FP16·BF16 |
| AdamW | [adam_api.h](include/adam_api.h) | 가중치와 두 모멘트를 GPU에 유지하며 계수는 고정합니다. |
| RVC 학습 | [train_api.h](include/train_api.h) | 48 kHz v2 F0 모델, 기울기 누적, 활성화 체크포인팅, 메모리 풀 공유, 학습 재개 |
| C++ | [resonavi.hpp](include/resonavi.hpp) | 벡터 기반 함수, 오류 예외 처리, Device와 AdamW 자원 관리 |

기존 함수는 연속된 호스트 배열을 받아 동기식으로 처리합니다. 새 `rvt_device_*` 연산은 CUDA 스트림에서 비동기식으로 실행합니다. 호스트에서 결과를 사용하기 전에 `rvt_device_sync_v1`으로 완료를 확인합니다. 크기는 원소 개수로 전달합니다. C 함수의 반환값이 0이 아니면 오류 메시지를 확인하고 출력을 폐기합니다. C++ 래퍼는 예외를 던집니다. 호스트 배열을 받는 개별 연산은 호출마다 메모리 할당과 전송 비용이 듭니다. 학습기는 GPU에 연산 상태를 유지합니다. 임의 계산 그래프 구성, 범용 자동미분, CPU 백엔드와 Python 모델 파일 직접 로드는 지원하지 않습니다.

## 소스 빌드 및 검사

Visual Studio 2022의 x64 C++ 빌드 도구와 CUDA Toolkit 12.8을 사용합니다. 소스 루트에서 실행합니다. 기본 빌드에는 SM 80·120 기계어와 compute 80 PTX가 포함됩니다. 특정 아키텍처만 빌드하려면 `RVT_ARCH` 환경 변수를 `sm_86`과 같은 값으로 지정합니다.

```bat
build.cmd
test.cmd
build\device_test.exe --benchmark
```

검사를 실행할 때마다 `build`에 합성 입력과 결과를 담는 새 폴더가 생성됩니다. [기울기 누적 검사](tests/verify_accumulation.py)는 선택 사항이며 Python 3.10 이상과 수 GiB의 임시 공간을 사용합니다.

```bat
python -B tests\verify_accumulation.py
```

학습에는 직접 준비한 신뢰할 수 있는 로컬 파일만 사용합니다. 모델, 녹음, 실제 학습 자료와 음성 변환 앱은 포함하지 않습니다.

## 라이선스

[MIT 라이선스](LICENSE)를 적용합니다. 소프트웨어의 사본이나 상당 부분을 재배포할 때 저작권과 이용 허가 고지를 함께 제공합니다. [외부 구성 요소 안내](NOTICE.md)를 확인합니다.
