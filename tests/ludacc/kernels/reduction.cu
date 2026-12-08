__global__ void reduction(const float* in, float* out) {
    __shared__ float scratch[256];
    unsigned t = threadIdx.x;
    scratch[t] = in[blockIdx.x * blockDim.x + t];
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) scratch[t] += scratch[t + stride];
        __syncthreads();
    }
    if (t == 0) out[blockIdx.x] = scratch[0];
}
