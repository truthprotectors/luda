__global__ void k() {
    if (threadIdx.x) __syncthreads();
}
