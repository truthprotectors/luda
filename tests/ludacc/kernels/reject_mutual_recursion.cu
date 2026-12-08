__device__ int second(int);
__device__ int first(int x) { return second(x); }
__device__ int second(int x) { return first(x); }
__global__ void bad(int* out) { out[0] = first(1); }
