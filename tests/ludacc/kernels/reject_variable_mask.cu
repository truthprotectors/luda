__global__ void k(int* p, unsigned mask) {
    p[threadIdx.x] = __any_sync(mask, 1);
}
