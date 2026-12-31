#include <metal_stdlib>
using namespace metal;

kernel void vector_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    unsigned i = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    out[i] = a[i] + b[i];
}
