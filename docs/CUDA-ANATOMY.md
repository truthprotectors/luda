# How CUDA is built, and the LUDA equivalent of every layer (2026-12-07)

CUDA is a stack of layers NVIDIA built over 18 years. On Apple Silicon, Apple already ships the bottom of the
stack (hardware driver, shader compiler, unified memory). What Apple never built is the CUDA-style *training*
stack on top. LUDA builds those layers.

| # | CUDA layer | What it does | Apple already has | LUDA builds |
|---|---|---|---|---|
| 0 | GPU hardware + SASS (machine code) | SMs, warps of 32, tensor cores, HBM | Apple GPU cores, SIMD-groups of 32, `simdgroup_matrix` units, 819 GB/s unified memory (M3 Ultra). ISA is private. | nothing (use via Metal) |
| 1 | Kernel driver `nvidia.ko` | memory mgmt, scheduling, page tables | AGX/IOGPU kernel driver (closed, macOS only) | nothing (cannot replace on macOS) |
| 2 | **PTX**: virtual ISA | stable target between compiler and driver | **AIR** (Apple IR, LLVM bitcode inside `.metallib`) | target AIR via the Metal compiler |
| 3 | **nvcc** compiler | CUDA C++ -> NVVM (LLVM) -> PTX -> `ptxas` -> SASS; splits host/device code | `xcrun metal` (MSL -> AIR -> metallib); MSL = C++14-based | **`ludacc`**: CUDA-dialect C++ -> MSL -> metallib. Kernel shim (threadIdx, `__shared__`, `__syncthreads`, `__shfl_*`, atomics) + host launch stubs |
| 4 | **Driver API** `libcuda` (`cuInit`, `cuModuleLoad`, `cuLaunchKernel`, streams, events) | load modules, launch kernels | Metal API (`MTLDevice`, `MTLLibrary`, `MTLComputePipelineState`, command queues/buffers, `MTLSharedEvent`) | **`libluda`**: `lu*` C API with CUDA driver-API shapes over Metal (KUDA-style rename): module = metallib, function = pipeline state, launch = `dispatchThreadgroups` |
| 5 | **Runtime API** `cudart` (`cudaMalloc`, `<<<>>>`, streams, events, Graphs, Unified Memory) | the friendly layer | unified memory is native: no H2D/D2H copies needed | `luda.runtime` (Python, exists) + C runtime on libluda; `luda.Event` timing; graph capture = Metal indirect command buffers |
| 6 | **Math libraries**: cuBLAS/cuBLASLt, cuDNN, CUTLASS, cuFFT, cuRAND, cuSPARSE | tuned GEMM, conv, attention, FFT, RNG | MPS / MPSGraph (inference-leaning), Accelerate (CPU), MLX (steel GEMM, fused SDPA fwd+bwd, quantized matmul) | **LUBLAS** (autotuned GEMM, quantized GEMM incl. GGUF K-quants + backward), **LUDNN** (fused LoRA, norm/rope/swiglu fwd+bwd, CE), **LUTLASS** (templated tiles on `simdgroup_matrix`) |
| 7 | **NCCL** collectives | all-reduce/gather/all-to-all over NVLink/IB | `mx.distributed` (ring TCP, JACCL RDMA over Thunderbolt 5) | **LCCL** = `luda.dist`: topology-aware mesh all-reduce, all-to-all for MoE, RDMA when enabled |
| 8 | Tools: nvidia-smi, Nsight, compute-sanitizer, CUPTI | monitor, profile, debug | Xcode GPU capture, Instruments Metal System Trace, `MTLCounterSampleBuffer`, shader validation, powermetrics | **`luda smi`**, **`luda prof`** (per-kernel timing trace), validation mode |
| 9 | Framework backends: PyTorch CUDA, JAX, TensorRT | users never touch CUDA directly | PyTorch MPS (weak for training), MLX | `luda train` (exists), torch PrivateUse1 backend (later) |

## Why this is feasible
- Layers 0-2 are Apple's and already work: we never write a driver or an ISA backend.
- Unified memory removes the whole cudaMemcpy/pinned-memory/UVM layer CUDA needs.
- The hard, valuable work is layers 3, 6 and 7: the compiler shim, the tuned kernels and the collectives.
  That is exactly where NVIDIA's moat is (cuBLAS/cuDNN/NCCL), and where LUDA spends its effort.

## Build order
1. `ludacc` v0 (layer 3): CUDA-subset kernels -> MSL, testable on Linux by snapshot, compiled on a Mac.
2. `luda.Event` + `luda prof` (5, 8): timing every kernel, so every later claim is measured.
3. LUBLAS quantized GEMM + backward (6): QLoRA on the fleet's GGUF models.
4. LCCL mesh all-reduce (7).
5. `libluda` C driver API (4) once ludacc emits metallibs.
