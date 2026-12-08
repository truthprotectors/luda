__global__ void k(int* p, int width) {
    p[threadIdx.x] = __shfl_sync(0xffffffffu, 1, 0, width);
}
