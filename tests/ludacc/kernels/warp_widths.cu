__global__ void warp_widths(unsigned* out, int selector) {
    unsigned lane = threadIdx.x & 31u;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i * 24 + 0] = __shfl_sync(0xffffffffu, lane, selector, 1);
    out[i * 24 + 1] = __shfl_xor_sync(0xffffffffu, lane, selector, 1);
    out[i * 24 + 2] = __shfl_down_sync(0xffffffffu, lane, selector, 1);
    out[i * 24 + 3] = __shfl_up_sync(0xffffffffu, lane, selector, 1);
    out[i * 24 + 4] = __shfl_sync(0xffffffffu, lane, selector, 2);
    out[i * 24 + 5] = __shfl_xor_sync(0xffffffffu, lane, selector, 2);
    out[i * 24 + 6] = __shfl_down_sync(0xffffffffu, lane, selector, 2);
    out[i * 24 + 7] = __shfl_up_sync(0xffffffffu, lane, selector, 2);
    out[i * 24 + 8] = __shfl_sync(0xffffffffu, lane, selector, 4);
    out[i * 24 + 9] = __shfl_xor_sync(0xffffffffu, lane, selector, 4);
    out[i * 24 + 10] = __shfl_down_sync(0xffffffffu, lane, selector, 4);
    out[i * 24 + 11] = __shfl_up_sync(0xffffffffu, lane, selector, 4);
    out[i * 24 + 12] = __shfl_sync(0xffffffffu, lane, selector, 8);
    out[i * 24 + 13] = __shfl_xor_sync(0xffffffffu, lane, selector, 8);
    out[i * 24 + 14] = __shfl_down_sync(0xffffffffu, lane, selector, 8);
    out[i * 24 + 15] = __shfl_up_sync(0xffffffffu, lane, selector, 8);
    out[i * 24 + 16] = __shfl_sync(0xffffffffu, lane, selector, 16);
    out[i * 24 + 17] = __shfl_xor_sync(0xffffffffu, lane, selector, 16);
    out[i * 24 + 18] = __shfl_down_sync(0xffffffffu, lane, selector, 16);
    out[i * 24 + 19] = __shfl_up_sync(0xffffffffu, lane, selector, 16);
    out[i * 24 + 20] = __shfl_sync(0xffffffffu, lane, selector, 32);
    out[i * 24 + 21] = __shfl_xor_sync(0xffffffffu, lane, selector, 32);
    out[i * 24 + 22] = __shfl_down_sync(0xffffffffu, lane, selector, 32);
    out[i * 24 + 23] = __shfl_up_sync(0xffffffffu, lane, selector, 32);
}
