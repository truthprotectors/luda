__global__ void k(int* p) {
    if (threadIdx.x) return;
    p[0] = __any_sync(0xffffffffu, 1);
}
