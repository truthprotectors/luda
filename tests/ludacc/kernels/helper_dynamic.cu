__device__ void store_shared(float* p, float v) { p[threadIdx.x] = v; }
__device__ float exchange(const float* in) {
    extern __shared__ float scratch[];
    store_shared(scratch, in[blockIdx.x * blockDim.x + threadIdx.x]);
    __syncthreads();
    return scratch[blockDim.x - 1 - threadIdx.x];
}
__global__ void helper_dynamic(const float* in, float* out) {
    out[blockIdx.x * blockDim.x + threadIdx.x] = exchange(in);
}
