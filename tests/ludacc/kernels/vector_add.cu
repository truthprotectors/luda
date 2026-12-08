__global__ void vector_add(const float* a, const float* b, float* out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] + b[i];
}
