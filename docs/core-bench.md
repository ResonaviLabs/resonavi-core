# RVC training benchmarks

**English** · [한국어](core-bench.ko.md) · [Training guide](training.md)

These historical runs measured the RVC training loop on one Windows PC with an RTX 5070 Ti (16 GiB) and CUDA 12.8. They cover two stages of development. **Compare rows within each experiment.** The runs used different memory policies, gradient scaling and training schedules.

- **Memory budget.** At batch 64, activation checkpointing and shared scratch buffers cut peak dedicated GPU memory by 46.7% and reduced throughput by 11.5%.
- **Throughput.** In the earlier FP16 comparison at batch 16, PyTorch processed 57.42 clips/s and C++ processed 44.35 clips/s. C++ used 5.81 GiB of dedicated GPU memory versus 9.60 GiB for PyTorch.

## Checkpointing, buffer reuse and accumulation

Each run processed 3,072 clips at physical batch 64. One update comprises a discriminator update followed by a generator update. Gradient accumulation increases the effective batch and reduces the number of updates for a fixed number of clips.

| Checkpointing and pooling | Effective batch | Accumulation | Updates | Clips/s | Peak dedicated GPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| Off | 64 | 1 | 48 | 45.09 | 12.46 |
| On | 64 | 1 | 48 | 39.90 | 6.64 |
| On | 128 | 2 | 24 | 38.32 | 6.92 |
| On | 256 | 4 | 12 | 37.76 | 6.92 |

At effective batch 64 the two runs produced identical loss traces and byte-identical inference weights. The peak shared GPU memory was 76 MiB in each run. At effective batch 256 the trainer fit four successive microbatches into a similar memory budget. It made only 12 updates, so final losses across batch sizes reflect different amounts of optimization.

This experiment used automatic FP16 gradient scaling, a 256 MiB cuDNN workspace limit and two warm-up steps followed by a state reset. Both options were enabled together using `--activation-checkpoint 1 --pool-opt 1`. The trainer recomputed activations for 12 decoder branches during backpropagation and reused temporary storage between the decoder and discriminator.

## Earlier PyTorch comparison

Each cell lists **PyTorch / C++**. This experiment used the earlier C++ trainer with fixed gradient scaling and an earlier memory layout. Each configuration ran once, with three warm-up steps and 288 measured clips. FP32 results came from an earlier run on the same PC.

### Throughput in clips per second

| Physical batch | FP32 | FP16 | BF16 |
|---:|---:|---:|---:|
| 1 | 6.40 / 6.14 | 16.23 / 13.78 | 16.52 / 13.69 |
| 2 | 8.97 / 7.53 | 26.01 / 23.20 | 21.48 / 23.11 |
| 4 | 10.93 / 8.30 | 35.78 / 21.96 | 25.16 / 21.36 |
| 8 | 12.66 / 10.93 | 46.60 / 31.93 | 27.12 / 31.69 |
| 16 | 16.22 / 13.59 | 57.42 / 44.35 | 29.60 / 44.45 |
| 24 | 16.69 / 13.98 | 55.70 / 43.74 | 28.65 / 43.79 |
| 32 | 0.79 / 13.78 | 5.28 / 46.65 | 1.43 / 46.55 |

### Peak dedicated GPU memory in GiB

| Physical batch | FP32 | FP16 | BF16 |
|---:|---:|---:|---:|
| 1 | 3.07 / 2.51 | 3.28 / 2.46 | 3.18 / 2.46 |
| 2 | 3.49 / 2.69 | 3.72 / 2.59 | 3.68 / 2.59 |
| 4 | 4.60 / 3.23 | 4.58 / 2.91 | 4.53 / 2.91 |
| 8 | 6.37 / 4.92 | 6.34 / 3.73 | 6.36 / 3.73 |
| 16 | 9.50 / 6.03 | 9.60 / 5.81 | 9.71 / 5.81 |
| 24 | 13.90 / 7.74 | 13.21 / 6.61 | 13.38 / 6.61 |
| 32 | 14.44 / 9.98 | 14.43 / 8.13 | 15.05 / 8.13 |

At batch 32 each run contained just nine updates. PyTorch's FP16 run peaked at 1,760 MiB of shared GPU memory, compared with 82 MiB at batch 16. The sharp drop in throughput coincided with memory pressure. Expect different results on other GPUs or with different cuDNN settings.

PyTorch 2.11.0+cu128 used fused AdamW and the deterministic cuDNN v7 path. Both trainers applied mixed precision to eligible convolutions, keeping master weights and optimizer state in FP32. FP16 used a fixed scale of 8 for convolution gradients and BF16 used 1.

**Numerical differences.** In a separate first-step check at batch 2, both configurations exceeded the 1% relative L2 gradient error threshold. The errors against PyTorch were 1.71% for FP16 and 4.45% for BF16. The first AdamW updates differed by 14.56% and 27.69% relative to the norm of the PyTorch update. These figures measure changes in parameters. They cannot predict listening quality.

## Measurement conditions

The 48 kHz RVC v2 F0 trainer processed 36 frames per clip (360 ms). The 96 overlapping clips covered just 7.84 s of unique speech from one speaker. The first experiment repeated the sequence 32 times and the PyTorch comparison repeated it three times. All runs used AdamW at a learning rate of 0.00005 and CUDA Graphs with TF32 disabled.

Timing included GPU batch selection, forward and backward passes, optimizer updates and synchronization. Data preparation, loading, warm-up, graph setup and saving were excluded. Windows GPU memory counters were sampled per process at roughly 40 ms intervals. Peaks can fall between samples. Background load varied across runs.

The trainer keeps intermediate tensors on the GPU. These results apply to training only. The individual host-buffer APIs have separate allocation and transfer costs. Voice Studio Native inference latency, long-term convergence and voice quality require separate tests.

## Run a small comparison locally

The [synthetic fixture](../examples/fixture.cpp) creates two clips. This example tests the two memory settings at batch 2. The original training data and weights are private, so the example uses a different workload. In PowerShell 7, start in the SDK's `bin` directory or the source build's `build` directory. Choose an unused `run-...` directory name for each comparison.

```powershell
$ErrorActionPreference = 'Stop'
.\fixture.exe run-bench 1234
if ($LASTEXITCODE) { throw 'fixture failed' }
Push-Location run-bench
try {
    foreach ($enabled in 0, 1) {
        $name = "trial$enabled"
        ..\train.exe --dataset mbclips --batch 2 --accum 1 --precision FP16 --graph 1 --warmup 2 --steps 10 --compact 1 --activation-checkpoint $enabled --pool-opt $enabled --prefix $name
        if ($LASTEXITCODE) { throw "training failed for $name" }
        Get-Content "results/$name.json" -Raw | ConvertFrom-Json |
            Select-Object activation_checkpoint, pool_opt, clips_per_sec, mean_ms, p50, p95, explicit_mib
    }
} finally {
    Pop-Location
}
```

`explicit_mib` counts allocations tracked by the trainer. Use the Windows per-process GPU memory counters to measure peak dedicated memory. For a separate numerical check, see [the accumulation test](../tests/verify_accumulation.py).
