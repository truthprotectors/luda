__device__ void use() { extern __shared__ float b[]; b[0] = 1.0f; }
__global__ void k() { extern __shared__ float a[]; use(); }
