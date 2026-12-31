#include <metal_stdlib>
using namespace metal;

kernel void dynamic_shared(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    threadgroup float* __ludacc_shared_0 [[threadgroup(0)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    
    unsigned t = __ludacc_tid.x;
    __ludacc_shared_0[t] = in[__ludacc_bid.x * __ludacc_bdim.x + t];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (unsigned stride = __ludacc_bdim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) __ludacc_shared_0[t] += __ludacc_shared_0[t + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    if (t == 0) out[__ludacc_bid.x] = __ludacc_shared_0[0];
}
