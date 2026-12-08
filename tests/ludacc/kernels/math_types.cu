#include <cuda_runtime.h>
#include <cuda_fp16.h>
__global__ void math_types(const __half* h, float4* out, char tag, float4 weights, __half bias, unsigned n) {
    unsigned i = threadIdx.x;
    if (i < n) {
        float x = float(h[i]) + float(bias);
        out[i] = make_float4(sqrtf(x), expf(x), logf(x), fmaf(x, weights.x, fminf(x, fmaxf(x, 1.0f))));
    }
}
