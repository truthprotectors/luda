#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
struct uint3 { unsigned x, y, z; };
extern __device__ const uint3 threadIdx, blockIdx, blockDim, gridDim;
typedef _Float16 half;
typedef _Float16 __half;
typedef float float4 __attribute__((ext_vector_type(4)));
__device__ float4 make_float4(float, float, float, float);
__device__ void __syncthreads();
__device__ float sqrtf(float);
__device__ float expf(float);
__device__ float logf(float);
__device__ float fmaf(float, float, float);
__device__ float fminf(float, float);
__device__ float fmaxf(float, float);
static const int warpSize = 32;
__device__ void __syncwarp(unsigned mask = 0xffffffffu);
__device__ unsigned __ballot_sync(unsigned, int);
__device__ int __any_sync(unsigned, int);
__device__ int __all_sync(unsigned, int);
__device__ int __shfl_sync(unsigned, int, int, int width = 32);
__device__ unsigned __shfl_sync(unsigned, unsigned, int, int width = 32);
__device__ float __shfl_sync(unsigned, float, int, int width = 32);
__device__ int __shfl_xor_sync(unsigned, int, int, int width = 32);
__device__ unsigned __shfl_xor_sync(unsigned, unsigned, int, int width = 32);
__device__ float __shfl_xor_sync(unsigned, float, int, int width = 32);
__device__ int __shfl_down_sync(unsigned, int, unsigned, int width = 32);
__device__ unsigned __shfl_down_sync(unsigned, unsigned, unsigned, int width = 32);
__device__ float __shfl_down_sync(unsigned, float, unsigned, int width = 32);
__device__ int __shfl_up_sync(unsigned, int, unsigned, int width = 32);
__device__ unsigned __shfl_up_sync(unsigned, unsigned, unsigned, int width = 32);
__device__ float __shfl_up_sync(unsigned, float, unsigned, int width = 32);
