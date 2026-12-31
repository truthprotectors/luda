__device__ float read_device(const float* data, unsigned i) {
    return data[i];
}
__device__ float reduce_shared(float* data) {
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) data[threadIdx.x] += data[threadIdx.x + stride];
        __syncthreads();
    }
    return data[0];
}
__device__ float helper_sum(const float* in) {
    __shared__ float scratch[256];
    scratch[threadIdx.x] = read_device(in, blockIdx.x * blockDim.x + threadIdx.x);
    __syncthreads();
    return reduce_shared(scratch);
}
__global__ void helper_shared(const float* in, float* out) {
    float sum = helper_sum(in);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}
