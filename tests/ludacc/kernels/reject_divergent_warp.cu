__global__ void k(int* p) {
    if (threadIdx.x < 16) p[0] = __ballot_sync(0xffffffffu, 1);
}
