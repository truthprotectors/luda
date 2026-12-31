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

kernel void warp_votes(
    device const int* in [[buffer(0)]],
    device uint* out [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]]
) {
    unsigned i = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    int p = in[i];
    unsigned ballot = __ludacc_ballot_sync(0xffffffffu, p);
    int any = __ludacc_any_sync(0xffffffffu, p);
    int all = __ludacc_all_sync(0xffffffffu, p);
    __ludacc_syncwarp();
    __ludacc_syncwarp(0xffffffffu);
    out[3 * i] = ballot;
    out[3 * i + 1] = any;
    out[3 * i + 2] = all;
}
