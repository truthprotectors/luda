__global__ void k(int* p) {
    p[threadIdx.x] = __shfl_sync(0xffffu, 1, 0);
}
