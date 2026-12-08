__global__ void index_2d(unsigned* out, unsigned width) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width) out[y * width + x] = gridDim.x * gridDim.y;
}
