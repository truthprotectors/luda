// Texture objects require unsupported resource bindings.
__global__ void bad(cudaTextureObject_t tex) {}
