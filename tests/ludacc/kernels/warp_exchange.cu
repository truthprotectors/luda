__global__ void warp_exchange(const int* in, int* out) {
    __shared__ int scratch[128];
    unsigned t = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + t;
    scratch[t] = in[i];
    __syncwarp(0xffffffffu);
    out[i] = scratch[(t & ~(warpSize - 1)) + 31 - (t & 31)];
}
