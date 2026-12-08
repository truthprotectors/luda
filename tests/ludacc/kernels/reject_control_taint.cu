__global__ void k() {
    int t=0; if (threadIdx.x) t=1; if (t) __syncthreads();
}
