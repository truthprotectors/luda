#include <metal_stdlib>
using namespace metal;

struct math_typesArgs {
    char tag;
    float4 weights;
    half bias;
    uint n;
};

kernel void math_types(
    device const half* h [[buffer(0)]],
    device float4* out [[buffer(1)]],
    constant math_typesArgs& __ludacc_args [[buffer(2)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]]
) {
    char tag = __ludacc_args.tag;
    float4 weights = __ludacc_args.weights;
    half bias = __ludacc_args.bias;
    uint n = __ludacc_args.n;
    unsigned i = __ludacc_tid.x;
    if (i < n) {
        float x = float(h[i]) + float(bias);
        out[i] = float4(metal::sqrt(x), metal::exp(x), metal::log(x), metal::fma(x, weights.x, metal::fmin(x, metal::fmax(x, 1.0f))));
    }
}
