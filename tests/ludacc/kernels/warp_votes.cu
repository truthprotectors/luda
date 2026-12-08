__global__ void warp_votes(const int* in, unsigned* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = in[i];
    unsigned ballot = __ballot_sync(0xffffffffu, p);
    int any = __any_sync(0xffffffffu, p);
    int all = __all_sync(0xffffffffu, p);
    __syncwarp();
    __syncwarp(0xffffffffu);
    out[3 * i] = ballot;
    out[3 * i + 1] = any;
    out[3 * i + 2] = all;
}
