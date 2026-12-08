#include <metal_stdlib>
using namespace metal;

template<typename T>
inline T __ludacc_shfl_sync(uint mask, T value, int src, int width, uint lane) {
    uint target = (lane & ~uint(width - 1)) + (uint(src) & uint(width - 1));
    return simd_shuffle(value, target);
}
template<typename T>
inline T __ludacc_shfl_xor_sync(uint mask, T value, int delta, int width, uint lane) {
    uint target = lane ^ uint(delta);
    bool valid = target < ((lane & ~uint(width - 1)) + uint(width));
    T shuffled = simd_shuffle(value, valid ? target : lane);
    return valid ? shuffled : value;
}
template<typename T>
inline T __ludacc_shfl_down_sync(uint mask, T value, uint delta, int width, uint lane) {
    bool valid = delta < uint(width) - (lane & uint(width - 1));
    T shuffled = simd_shuffle(value, valid ? lane + delta : lane);
    return valid ? shuffled : value;
}
template<typename T>
inline T __ludacc_shfl_up_sync(uint mask, T value, uint delta, int width, uint lane) {
    bool valid = delta <= (lane & uint(width - 1));
    T shuffled = simd_shuffle(value, valid ? lane - delta : lane);
    return valid ? shuffled : value;
}
inline uint __ludacc_ballot_sync(uint mask, int p) { return uint(static_cast<simd_vote::vote_t>(simd_ballot(bool(p)))); }
inline int __ludacc_any_sync(uint mask, int p) { return int(simd_any(bool(p))); }
inline int __ludacc_all_sync(uint mask, int p) { return int(simd_all(bool(p))); }
inline void __ludacc_syncwarp(uint mask = 0xffffffffu) {
    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

inline float __ludacc_warp_reduce_helper_1(float value, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim);
inline float __ludacc_warp_reduce_helper_1(float value, uint3 __ludacc_tid, uint3 __ludacc_bid, uint3 __ludacc_bdim) {
    for (int delta = 32 / 2; delta > 0; delta /= 2) {
        value += __ludacc_shfl_down_sync(0xffffffffu, value, delta, 32, (__ludacc_tid.x & 31u));
    }
    return value;
}

kernel void warp_reduce(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    unsigned i = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    float sum = __ludacc_warp_reduce_helper_1(in[i], __ludacc_tid, __ludacc_bid, __ludacc_bdim);
    if ((__ludacc_tid.x & (32 - 1)) == 0) out[i / 32] = sum;
}
