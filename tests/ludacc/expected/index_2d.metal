#include <metal_stdlib>
using namespace metal;

struct index_2dArgs {
    uint width;
};

kernel void index_2d(
    device uint* out [[buffer(0)]],
    constant index_2dArgs& __ludacc_args [[buffer(1)]],
    uint3 __ludacc_tid [[thread_position_in_threadgroup]],
    uint3 __ludacc_bid [[threadgroup_position_in_grid]],
    uint3 __ludacc_bdim [[threads_per_threadgroup]],
    uint3 __ludacc_gdim [[threadgroups_per_grid]]
) {
    uint width = __ludacc_args.width;
    unsigned x = __ludacc_bid.x * __ludacc_bdim.x + __ludacc_tid.x;
    unsigned y = __ludacc_bid.y * __ludacc_bdim.y + __ludacc_tid.y;
    if (x < width) out[y * width + x] = __ludacc_gdim.x * __ludacc_gdim.y;
}
