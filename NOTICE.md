# Acknowledgements

The RVC example follows the architecture and training conventions of [Retrieval-based Voice Conversion WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI). The original MIT notices are preserved in [LICENSE](LICENSE).

This project calls NVIDIA CUDA Runtime, cuBLAS, cuFFT and cuDNN. These components and their drivers are supplied separately and remain subject to their own terms. The SDK uses the shared CUDA runtime. It does not include CUDA Toolkit redistributables, cuDNN, voice models, learned parameters, datasets or third-party recordings.

The tests synthesize their inputs locally. An SDK build is an experimental, unsigned binary. Source and build instructions are provided so you can rebuild it locally.
