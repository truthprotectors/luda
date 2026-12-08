__device__ void use(float* p) { p[0] = 1.0f; }
__global__ void k(float* out) { __shared__ float s[32]; use(out); use(s); }
