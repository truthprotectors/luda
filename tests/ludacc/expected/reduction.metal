#include <metal_stdlib>
using namespace metal;

kernel void reduction(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    threadgroup float scratch[256];
    unsigned t = __ludacc_tid.x;
    scratch[t] = in[__ludacc_bid.x * __ludacc_bdim.x + t];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (unsigned stride = __ludacc_bdim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) scratch[t] += scratch[t + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (t == 0) out[__ludacc_bid.x] = scratch[0];
}
