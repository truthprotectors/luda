// Device constant symbols need explicit runtime bindings.
__constant__ float weights[4];
__global__ void bad(float* out) { out[0] = weights[0]; }
