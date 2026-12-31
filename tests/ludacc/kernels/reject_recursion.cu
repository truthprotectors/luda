__device__ int recurse(int x) {
    return recurse(x - 1);
}
__global__ void bad(int* out) { out[0] = recurse(1); }
