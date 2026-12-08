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

struct warp_widthsArgs {
    int selector;
};

kernel void warp_widths(
    device uint* out [[buffer(0)]],
    constant warp_widthsArgs& __ludacc_args [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    int selector = __ludacc_args.selector;
    unsigned lane = __ludacc_tid.x & 31u;
    unsigned i = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    out[i * 24 + 0] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 1, (__ludacc_tid.x & 31u));
    out[i * 24 + 1] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 1, (__ludacc_tid.x & 31u));
    out[i * 24 + 2] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 1, (__ludacc_tid.x & 31u));
    out[i * 24 + 3] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 1, (__ludacc_tid.x & 31u));
    out[i * 24 + 4] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 2, (__ludacc_tid.x & 31u));
    out[i * 24 + 5] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 2, (__ludacc_tid.x & 31u));
    out[i * 24 + 6] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 2, (__ludacc_tid.x & 31u));
    out[i * 24 + 7] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 2, (__ludacc_tid.x & 31u));
    out[i * 24 + 8] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 4, (__ludacc_tid.x & 31u));
    out[i * 24 + 9] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 4, (__ludacc_tid.x & 31u));
    out[i * 24 + 10] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 4, (__ludacc_tid.x & 31u));
    out[i * 24 + 11] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 4, (__ludacc_tid.x & 31u));
    out[i * 24 + 12] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 8, (__ludacc_tid.x & 31u));
    out[i * 24 + 13] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 8, (__ludacc_tid.x & 31u));
    out[i * 24 + 14] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 8, (__ludacc_tid.x & 31u));
    out[i * 24 + 15] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 8, (__ludacc_tid.x & 31u));
    out[i * 24 + 16] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 16, (__ludacc_tid.x & 31u));
    out[i * 24 + 17] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 16, (__ludacc_tid.x & 31u));
    out[i * 24 + 18] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 16, (__ludacc_tid.x & 31u));
    out[i * 24 + 19] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 16, (__ludacc_tid.x & 31u));
    out[i * 24 + 20] = __ludacc_shfl_sync(0xffffffffu, lane, selector, 32, (__ludacc_tid.x & 31u));
    out[i * 24 + 21] = __ludacc_shfl_xor_sync(0xffffffffu, lane, selector, 32, (__ludacc_tid.x & 31u));
    out[i * 24 + 22] = __ludacc_shfl_down_sync(0xffffffffu, lane, selector, 32, (__ludacc_tid.x & 31u));
    out[i * 24 + 23] = __ludacc_shfl_up_sync(0xffffffffu, lane, selector, 32, (__ludacc_tid.x & 31u));
}
