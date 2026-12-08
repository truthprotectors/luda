__device__ float warp_sum(float value) {
    for (int delta = warpSize / 2; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    return value;
}
__global__ void warp_reduce(const float* in, float* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = warp_sum(in[i]);
    if ((threadIdx.x & (warpSize - 1)) == 0) out[i / warpSize] = sum;
}
