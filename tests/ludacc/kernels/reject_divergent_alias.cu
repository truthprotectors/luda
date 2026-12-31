__global__ void k() {
    unsigned t = threadIdx.x; if (t < 16) __syncthreads();
}
