# Native training example

The trainer accepts a fixed single-speaker RVC v2 F0 topology with 48 kHz audio, 36 frames and 17,280 samples per clip. Use the generator to try the entire training loop without real recordings. It creates 725 parameter tensors and two synthetic clips. The weights have no trained voice.

## Synthetic run

From the source root after `build.cmd`, use the following commands. For the binary SDK, start in `bin` instead of `build`. Choose a new directory name for each invocation of `fixture.exe`.

```bat
cd build
fixture.exe run-demo 1234
cd run-demo
..\train.exe --dataset mbclips --batch 1 --accum 2 --activation-checkpoint 1 --pool-opt 1 --precision FP16 --graph 1 --steps 2 --warmup 1 --compact 1 --prefix first --save-state work/first.state
..\train.exe --dataset mbclips --batch 1 --accum 2 --activation-checkpoint 1 --pool-opt 1 --precision FP16 --graph 1 --steps 1 --warmup 1 --compact 1 --prefix resumed --resume work/first.state
```

Expect `results/first.json`, `results/resumed.json`, the corresponding compact weight files under `work`, and one large optimizer checkpoint. Allow several GiB of free disk space. The CLI uses the current directory. The C API takes an explicit workspace and the same option/value pairs without the executable name. A prefix is required by the C API. The caller is responsible for avoiding collisions. Only one training job can run in the DLL at a time.

The binary tensor format is internal to this example. Use only trusted local workspaces. Checkpoints do not authenticate a source. The loader expects `work/init.bin` and a directory of contiguous records such as `work/mbclips/0000.bin`. Refer to [fixture.cpp](../examples/fixture.cpp) and [data.cuh](../src/data.cuh) for the exact layout. PTH ingestion and feature extraction are outside this interface.

## Controls

The CLI and C API require a complete numeric value for each option. Use whole numbers for counts such as `--batch` and `--steps`. Learning rates accept scientific notation such as `--lr 5e-5`. The trainer rejects `--batch 1.5`, `--lr 0.00005oops` and nonfinite learning rates before training starts.

| Flag | Default | Behavior |
|---|---:|---|
| `--batch` | 1 | Physical batch, at most 96 and at most the number of prepared clips |
| `--accum` | 1 | Microbatches per optimizer step. Effective batch is the product, at most 4096 |
| `--activation-checkpoint` | 0 | Set to 1 to recompute 12 decoder residual branches during backward |
| `--pool-opt` | 0 | Set to 1 to reuse scratch pages between decoder and discriminator |
| `--compact-disc` | 1 | Reuse discriminator activation buffers in place |
| `--workspace-mib` | 256 | Upper bound on a single shared cuDNN workspace |
| `--precision` | FP32 | FP32, FP16 or BF16 for eligible convolutions |
| `--scale-mode` | auto for FP16 | FP16 auto starts at 8, halves on rejected attempts and grows after 128 clean updates. Other formats default to fixed |
| `--graph` | 0 | Enable CUDA Graphs with 1 |
| `--steps` | 20 | Additional optimizer updates per network, excluding warmup |
| `--lr` | 0.00005 | Constant learning rate for both optimizers |
| `--compact` | 0 | Set to 1 for inference weights only. Use `--save-state` for a resumable checkpoint |

The iterator cycles across all available clips. Effective batch sizes can exceed the number of unique clips. An accumulation step first averages the discriminator gradients in FP32, updates the discriminator, then averages generator gradients against that updated discriminator. It reuses the final forward tape and replays earlier microbatches with the same input and noise. Failed attempts replay only the affected phase. Each optimizer advances once per accepted logical step.

The diagnostic loss row is averaged over all microbatches. Audio and debug tensors represent the most recently evaluated generator microbatch, which is the first in input order. The JSON `batch` field and `RvtResultV1.batch` describe the physical batch. `effective_batch`, `processed_clips` and `clips_per_sec` include accumulation. Native checkpoint v3 stores the accumulation factor and validates it before resume. Keep dataset order, precision, learning rate and numerical settings unchanged for reproducible comparisons. Reductions at different physical batch sizes can round differently.

## 한국어 요약

명령줄과 C API에서 `--batch`와 `--steps` 같은 개수는 정수로 입력합니다. 학습률은 `--lr 5e-5`처럼 지수 표기법으로도 입력할 수 있습니다. `--batch 1.5`, `--lr 0.00005oops`처럼 형식이 잘못되었거나 학습률이 무한대 또는 NaN이면 학습을 시작하기 전에 오류를 반환합니다.

합성 입력을 만든 뒤 위 명령으로 학습과 재개를 확인합니다. `--batch 64 --accum 4`는 64개씩 네 번 처리해 판별기와 생성기를 각각 한 번 갱신합니다. 이 설정에는 최소 64개의 준비된 입력이 필요합니다. 예제의 합성 입력은 2개이므로 예제 명령은 물리 배치 1로 실행합니다.

`--activation-checkpoint 1`은 역전파 때 디코더의 잔차 분기를 다시 계산해 저장 공간을 줄입니다. `--pool-opt 1`은 디코더와 판별기가 서로 다른 시점에 쓰는 임시 공간을 공유합니다. `--save-state`는 학습 재개용 파일을 저장합니다. 학습 중의 활성화 재계산과 디스크 저장은 별도 기능입니다. 같은 양의 입력을 사용해도 유효 배치가 커지면 갱신 횟수가 감소하므로 손실과 음질을 함께 확인합니다.
