#include <metal_stdlib>
using namespace metal;

inline float __ludacc_helper_shared_helper_1(device const float* in, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0);
inline float __ludacc_helper_shared_helper_2(device const float* data, uint i, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0);
inline float __ludacc_helper_shared_helper_3(threadgroup float* data, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0);
inline float __ludacc_helper_shared_helper_1(device const float* in, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0) {
    
    __ludacc_shared_0[__ludacc_tid.x] = __ludacc_helper_shared_helper_2(in, __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x, __ludacc_tid, __ludacc_bid, __ludacc_bdim, __ludacc_shared_0);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    return __ludacc_helper_shared_helper_3(__ludacc_shared_0, __ludacc_tid, __ludacc_bid, __ludacc_bdim, __ludacc_shared_0);
}

inline float __ludacc_helper_shared_helper_2(device const float* data, uint i, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0) {
    return data[i];
}

inline float __ludacc_helper_shared_helper_3(threadgroup float* data, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0) {
    for (unsigned stride = __ludacc_bdim.x / 2; stride > 0; stride /= 2) {
        if (__ludacc_tid.x < stride) data[__ludacc_tid.x] += data[__ludacc_tid.x + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    return data[0];
}

kernel void helper_shared(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    threadgroup float __ludacc_shared_0[256];
    float sum = __ludacc_helper_shared_helper_1(in, __ludacc_tid, __ludacc_bid, __ludacc_bdim, __ludacc_shared_0);
    if (__ludacc_tid.x == 0) out[__ludacc_bid.x] = sum;
}
