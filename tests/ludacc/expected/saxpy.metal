#include <metal_stdlib>
using namespace metal;

struct saxpyArgs {
    float a;
    uint n;
};

kernel void saxpy(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant saxpyArgs& __ludacc_args [[buffer(2)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    float a = __ludacc_args.a;
    uint n = __ludacc_args.n;
    unsigned i = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    if (i < n) y[i] = a * x[i] + y[i];
}
