#include <metal_stdlib>
using namespace metal;

inline float __ludacc_helper_dynamic_helper_1(device const float* in, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0);
inline void __ludacc_helper_dynamic_helper_2(threadgroup float* p, float v, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0);
inline float __ludacc_helper_dynamic_helper_1(device const float* in, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0) {
    
    __ludacc_helper_dynamic_helper_2(__ludacc_shared_0, in[__ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x], __ludacc_tid, __ludacc_bid, __ludacc_bdim, __ludacc_shared_0);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    return __ludacc_shared_0[__ludacc_bdim.x - 1 - __ludacc_tid.x];
}

inline void __ludacc_helper_dynamic_helper_2(threadgroup float* p, float v, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim, threadgroup float* __ludacc_shared_0) { p[__ludacc_tid.x] = v; }

kernel void helper_dynamic(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    threadgroup float* __ludacc_shared_0 [[threadgroup(0)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    out[__ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x] = __ludacc_helper_dynamic_helper_1(in, __ludacc_tid, __ludacc_bid, __ludacc_bdim, __ludacc_shared_0);
}
