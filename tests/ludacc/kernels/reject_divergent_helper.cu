__device__ void barrier() { __syncthreads(); }
__global__ void k() { if (threadIdx.x) barrier(); }
