__device__ void barrier(unsigned t) { if (t) __syncthreads(); }
__global__ void k() { barrier(threadIdx.x); }
