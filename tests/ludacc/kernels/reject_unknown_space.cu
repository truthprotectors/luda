__device__ void use(float* p) { p[0] = 1.0f; }
__global__ void k() { use(nullptr); }
