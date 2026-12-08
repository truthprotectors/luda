"""Direct packed-weight Metal GEMM, with double-buffered tiles and float32 accumulation."""
from functools import lru_cache
import mlx.core as mx
from luda.kernel import Kernel
from .reference import BLOCK_BYTES, format_name
from .dispatch import choose_tile

HEADER = r'''
#include <metal_simdgroup_matrix>
inline float lb_half(const device uchar* p) {
    return float(as_type<half>(ushort(uint(p[0]) | (uint(p[1]) << 8))));
}
// One coefficient pair per 32-value chunk (two signed scales for Q6).
template <int F> inline float2 lb_coeff(const device uchar* p, uint i) {
    if (F == 4) {
        uint g = i/32;
        const device uchar* s = p+4;
        uint sc = g < 4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
        uint mn = g < 4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
        return float2(lb_half(p)*float(sc), lb_half(p+2)*float(mn));
    } else {
        float d = lb_half(p+208);
        uint g = (i/32)*2;
        return float2(d*float(as_type<char>(p[192+g])),
                      d*float(as_type<char>(p[193+g])));
    }
}
template <int F> inline float lb_decode(const device uchar* p, uint i, float2 c) {
    if (F == 4) {
        uint q = (p[16+(i/64)*32+i%32] >> (4*((i/32)%2))) & 15;
        return c.x*float(q)-c.y;
    } else {
        uint h = i/128, j = i%128, lane = j%32, quarter = j/32;
        uint lo = (p[h*64+lane+(quarter%2)*32] >> (4*(quarter/2))) & 15;
        uint hi = (p[128+h*32+lane] >> (2*quarter)) & 3;
        return (i%32 < 16 ? c.x : c.y)*float(int(lo | (hi<<4))-32);
    }
}
// Steel's BaseMMAFrag<float,8,8>::get_coord mapping. Each lane owns
// two adjacent elements; explicit conversion permits half/bfloat/float staging.
template <typename V>
inline void lb_fragment(thread simdgroup_matrix<float,8,8>& f,
                        const threadgroup V* p, uint stride, uint lane,
                        bool transpose = false) {
    uint fm = ((lane/4)&4) + ((lane/2)%4);
    uint fn = ((lane/4)&2)*2 + (lane%2)*2;
    f.thread_elements()[0] = float(p[transpose ? fn*stride+fm : fm*stride+fn]);
    f.thread_elements()[1] = float(p[transpose ? (fn+1)*stride+fm : fm*stride+fn+1]);
}
// Byte-aligned vector reads also work for the 210-byte Q6 row stride.
inline uint lb_word(const device uchar* p) {
    return as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(p));
}
// Four consecutive weights within one 32-value chunk. Q6 needs one low
// word and one high word; no per-weight address calculation or byte loads.
template <int F> inline float4 lb_decode4(const device uchar* p, uint i, float2 c) {
    uint lo, hi = 0;
    if (F == 4) {
        lo = lb_word(p+16+(i/64)*32+i%32) >> (4*((i/32)%2));
    } else {
        uint h = i/128, quarter = (i%128)/32;
        lo = lb_word(p+h*64+i%32+(quarter%2)*32) >> (4*(quarter/2));
        hi = lb_word(p+128+h*32+i%32) >> (2*quarter);
    }
    uint4 shifts = uint4(0, 8, 16, 24);
    uint4 q = (uint4(lo) >> shifts) & uint4(15);
    if (F == 4) return c.x*float4(q)-c.y;
    q |= ((uint4(hi) >> shifts) & uint4(3)) << 4;
    return (i%32 < 16 ? c.x : c.y)*float4(int4(q)-32);
}
// Scalar fallback supports MLX's software bfloat type as well as native types.
// The half/float overloads use vector reads, including unaligned row starts.
template <typename S> inline float4 lb_load4(const device S* p) {
    return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 lb_load4(const device half* p) {
    return float4(*reinterpret_cast<const device packed_half4*>(p));
}
inline float4 lb_load4(const device float* p) {
    return float4(*reinterpret_cast<const device packed_float4*>(p));
}
// Each SIMD group owns sixteen chunks. Lanes 0..15 read their own chunk's
// coefficients in parallel; eight lanes then cooperate on each packed row.
// B stays in packed-row orientation, including for dX. No metadata barrier.
template <int F, bool TRANS, typename S, int BM = 64>
inline void lb_stage(const device S* x, const device uchar* w,
                     threadgroup S* a, threadgroup half* b,
                     uint row0, uint col0, uint r0, uint M, uint N, uint K,
                     uint tid, uint sg, uint lane) {
    uint R = TRANS ? N : K;
    for (uint t = tid*4; t < BM*32; t += 128*4) {
        uint m = row0+t/32, r = r0+t%32;
        threadgroup S* dst = a+(t/32)*40+t%32;
        if (m < M && r+3 < R) {
            // Copy bits: ushort4 also supports MLX's software bfloat type.
            // Packed source vectors permit ragged dX row strides, e.g. N=19.
            const device S* src = x+size_t(m)*R+r;
            if (sizeof(S) == 4)
                *reinterpret_cast<threadgroup float4*>(dst) =
                    float4(*reinterpret_cast<const device packed_float4*>(src));
            else
                *reinterpret_cast<threadgroup ushort4*>(dst) =
                    ushort4(*reinterpret_cast<const device packed_ushort4*>(src));
        } else {
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < 4; ++q)
                dst[q] = m < M && r+q < R ? x[size_t(m)*R+r+q] : S(0);
        }
    }
    constexpr uint B = F == 4 ? 144 : 210;
    constexpr uint chunks = TRANS ? 2 : 1;
    constexpr uint stride = TRANS ? 72 : 40;
    uint cj = sg*16+lane;
    uint cr = TRANS ? r0+cj/chunks : col0+cj;
    uint ck = TRANS ? col0+(cj%chunks)*32 : r0;
    float2 coeff = float2(0);
    if (lane < 16 && cr < N)
        coeff = lb_coeff<F>(w+(size_t(cr)*(K/256)+ck/256)*B, ck%256);
    _Pragma("clang loop unroll(full)")
    for (uint group = 0; group < 4; ++group) {
        uint owner = group*4+lane/8;
        uint j = sg*16+owner;
        uint wr = TRANS ? r0+j/chunks : col0+j;
        uint wk = TRANS ? col0+(j%chunks)*32 : r0;
        float2 c = float2(simd_shuffle(coeff.x, owner), simd_shuffle(coeff.y, owner));
        half4 v = half4(0);
        if (wr < N) {
            const device uchar* p = w+(size_t(wr)*(K/256)+wk/256)*B;
            v = half4(lb_decode4<F>(p, wk%256+(lane%8)*4, c));
        }
        *reinterpret_cast<threadgroup half4*>(b+(j/chunks)*stride+(j%chunks)*32+(lane%8)*4) = v;
    }
}

'''

SMALL = r"""
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint col0 = threadgroup_position_in_grid.x*16 + sg*4;
uint row = threadgroup_position_in_grid.y;
uint R = TRANS ? N : K, C = TRANS ? K : N;
constexpr uint B = F == 4 ? 144 : 210;
float sums[4] = {0, 0, 0, 0};
if (!TRANS) {
    for (uint k0 = 0; k0 < K; k0 += 256) {
        // Lane L owns column L/8 and chunk L%8, so all coefficients
        // for four complete super-blocks are fetched in one parallel step.
        uint cc = col0+lane/8;
        float2 coeff = float2(0);
        if (cc < C)
            coeff = lb_coeff<F>(w+(size_t(cc)*(K/256)+k0/256)*B, (lane%8)*32);
        // One low word covers two quartets: Q4 halves are 32 apart,
        // Q6 halves are 64 apart. Reuse both x vectors across four rows.
        uint i = F == 4 ? (lane/8)*64+(lane%8)*4
                        : (lane/16)*128+(lane%16)*4;
        uint other = i+(F == 4 ? 32 : 64);
        float4 xa = lb_load4(x+size_t(row)*R+k0+i);
        float4 xb = lb_load4(x+size_t(row)*R+k0+other);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; ++j) {
            float2 ca = float2(simd_shuffle(coeff.x, j*8+i/32),
                               simd_shuffle(coeff.y, j*8+i/32));
            float2 cb = float2(simd_shuffle(coeff.x, j*8+other/32),
                               simd_shuffle(coeff.y, j*8+other/32));
            uint col = col0+j;
            if (col < C) {
                const device uchar* p = w+(size_t(col)*(K/256)+k0/256)*B;
                uint lo = lb_word(p+(F == 4 ? 16+(i/64)*32+i%32
                                                      : (i/128)*64+i%64));
                uint4 shifts = uint4(0, 8, 16, 24);
                uint4 qa = (uint4(lo) >> shifts)&15;
                uint4 qb = (uint4(lo) >> (shifts+4))&15;
                float4 va, vb;
                if (F == 4) {
                    va = ca.x*float4(qa)-ca.y;
                    vb = cb.x*float4(qb)-cb.y;
                } else {
                    uint hi = lb_word(p+128+(i/128)*32+i%32);
                    uint shift = 2*((i%128)/32);
                    qa |= ((uint4(hi) >> (shifts+shift))&3)<<4;
                    qb |= ((uint4(hi) >> (shifts+shift+4))&3)<<4;
                    va = (i%32 < 16 ? ca.x : ca.y)*float4(int4(qa)-32);
                    vb = (other%32 < 16 ? cb.x : cb.y)*float4(int4(qb)-32);
                }
                sums[j] += dot(xa, va)+dot(xb, vb);
            }
        }
    }
} else {
    // Adjacent output columns share a block and coefficient pair. Lanes
    // reduce independent packed rows; no device transpose or atomic needed.
    for (uint r = lane; r < R; r += 32) {
        const device uchar* p = w+(size_t(r)*(K/256)+col0/256)*B;
        float2 c = lb_coeff<F>(p, col0%256);
        float xv = float(x[size_t(row)*R+r]);
        float4 values = lb_decode4<F>(p, col0%256, c);
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < 4; ++j)
            sums[j] += xv*values[j];
    }
}
_Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
for (uint j = 0; j < 4; ++j) {
    float sum = simd_sum(sums[j]);
    if (lane == 0 && col0+j < C) out[size_t(row)*C+col0+j] = static_cast<T>(sum);
}
"""

TILED = r"""
uint tid = thread_position_in_threadgroup.x;
uint sg = simdgroup_index_in_threadgroup;
uint lane = thread_index_in_simdgroup;
uint row0 = threadgroup_position_in_grid.y*64;
uint col0 = threadgroup_position_in_grid.x*64;
uint R = TRANS ? N : K, C = TRANS ? K : N;
// 16-byte row padding follows Steel. Maximum allocation is 30 KiB with
// float32 A, half B; half/bfloat A requires 20 KiB. No output scratch tile.
constexpr uint AS = 64*40;
constexpr uint BS = TRANS ? 32*72 : 64*40;
constexpr uint LD = TRANS ? 72 : 40;
threadgroup S a[2*AS];
threadgroup half b[2*BS];
simdgroup_matrix<float,8,8> acc[4][4];
_Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
for (uint i = 0; i < 4; ++i) {
    _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
    for (uint j = 0; j < 4; ++j)
        acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
}
lb_stage<F,TRANS>(x,w,a,b,row0,col0,0,M,N,K,tid,sg,lane);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r0 = 0, tile = 0; r0 < R; r0 += 32, ++tile) {
    uint current = tile&1, next = current^1;
    // Fill the alternate buffer before consuming this one. Independent SIMD
    // groups can overlap staging with MMA; a single barrier publishes the next
    // tile and protects the old buffer before it is reused two iterations later.
    if (r0+32 < R)
        lb_stage<F,TRANS>(x,w,a+next*AS,b+next*BS,
                         row0,col0,r0+32,M,N,K,tid,sg,lane);
    _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
    for (uint k = 0; k < 32; k += 8) {
        simdgroup_matrix<float,8,8> aa[4], bb[4];
        _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
        for (uint i = 0; i < 4; ++i) {
            lb_fragment(aa[i],a+current*AS+((sg/2)*32+i*8)*40+k,40,lane);
            uint n = (sg%2)*32+i*8;
            lb_fragment(bb[i],b+current*BS+(TRANS ? k*LD+n : n*LD+k),
                        LD,lane,!TRANS);
        }
        _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
        for (uint i = 0; i < 4; ++i) {
            _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
            for (uint j = 0; j < 4; ++j)
                simdgroup_multiply_accumulate(acc[i][j],aa[i],bb[j],acc[i][j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint fm = ((lane/4)&4) + ((lane/2)%4);
uint fn = ((lane/4)&2)*2 + (lane%2)*2;
_Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
for (uint i = 0; i < 4; ++i) {
    uint m = row0+(sg/2)*32+i*8+fm;
    _Pragma("clang loop unroll(full)")  // plain "#pragma unroll" left acc[][] spilled: 13.7x slower on M3 Ultra
    for (uint j = 0; j < 4; ++j) {
        uint n = col0+(sg%2)*32+j*8+fn;
        if (m < M && n < C) out[size_t(m)*C+n] = static_cast<T>(acc[i][j].thread_elements()[0]);
        if (m < M && n+1 < C) out[size_t(m)*C+n+1] = static_cast<T>(acc[i][j].thread_elements()[1]);
    }
}
"""


def _tile_source(bm=64):
    if bm not in (32, 64):
        raise ValueError('tile rows must be 32 or 64')
    if bm == 64:
        return TILED
    # Split the original shared A/B load loop only for the smaller tile:
    # A has two fragments while B still has four. Preserve the 64x64 source.
    tiled = TILED.replace(
        '            uint n = (sg%2)*32+i*8;\n            lb_fragment(bb[i],',
        '        }\n        _Pragma("clang loop unroll(full)")\n'
        '        for (uint j = 0; j < 4; ++j) {\n'
        '            uint n = (sg%2)*32+j*8;\n            lb_fragment(bb[j],')
    return (tiled.replace('grid.y*64', 'grid.y*32')
            .replace('AS = 64*40', 'AS = 32*40')
            .replace('acc[4][4]', 'acc[2][4]')
            .replace('aa[4], bb[4]', 'aa[2], bb[4]')
            .replace('i < 4', 'i < 2')
            .replace('(sg/2)*32', '(sg/2)*16')
            .replace('lb_stage<F,TRANS>', 'lb_stage<F,TRANS,S,32>'))


def _ablation_source(mode, bm=64):
    """Diagnostic variants of the production tile loop, not alternative kernels."""
    tiled = _tile_source(bm)
    stage = f'lb_stage<F,TRANS,S,{bm}>'
    if mode == 'full':
        return tiled
    if mode == 'mma-only':
        # Both ping-pong slots must be initialized. Repeated use of the first
        # reduction tile makes the output non-production but fully observable.
        source = tiled.replace(
            'threadgroup_barrier(mem_flags::mem_threadgroup);',
            stage + '(x,w,a+AS,b+BS,row0,col0,0,M,N,K,tid,sg,lane);\n'
            'threadgroup_barrier(mem_flags::mem_threadgroup);', 1)
        return source.replace('if (r0+32 < R)', 'if (false && r0+32 < R)')
    if mode != 'staging-only':
        raise ValueError(f'unknown ablation: {mode}')
    # Keep the production staging, buffer order and barriers. Consume every
    # staged element so the compiler cannot delete otherwise-unused copies.
    prefix = tiled[:tiled.index('simdgroup_matrix<float,8,8> acc')]
    checksum = r'''
float sink = 0;
lb_stage<F,TRANS>(x,w,a,b,row0,col0,0,M,N,K,tid,sg,lane);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint r0 = 0, tile = 0; r0 < R; r0 += 32, ++tile) {
    uint current = tile&1, next = current^1;
    if (r0+32 < R)
        lb_stage<F,TRANS>(x,w,a+next*AS,b+next*BS,
                         row0,col0,r0+32,M,N,K,tid,sg,lane);
    for (uint t = tid; t < 64*32; t += 128) {
        sink += float(a[current*AS+(t/32)*40+t%32]);
    }
    for (uint t = tid; t < 64*32; t += 128) {
        constexpr uint width = TRANS ? 64 : 32;
        sink += float(b[current*BS+(t/width)*LD+t%width]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
uint tile_id = threadgroup_position_in_grid.y*((C+63)/64)+threadgroup_position_in_grid.x;
out[size_t(tile_id)*128+tid] = sink;
'''
    return prefix + checksum.replace('lb_stage<F,TRANS>', stage).replace(
        't < 64*32; t += 128) {\n        sink += float(a',
        f't < {bm}*32; t += 128) {{\n        sink += float(a')


@lru_cache(None)
def _kernel(small, bm=64):
    return Kernel('lublas_small' if small else f'lublas_tiled_{bm}', ['x', 'w'], ['out'],
                  SMALL if small else _tile_source(bm), header=HEADER)


def _matmul(x, w, kind, transpose, output_dtype=None):
    kind = format_name(kind)
    if x.ndim != 2 or w.ndim != 2 or w.dtype != mx.uint8:
        raise ValueError('expected rank-2 activations and rank-2 uint8 packed weights')
    if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError('activations must be fp16, bf16, or fp32')
    n, packed = w.shape
    if not n or not packed or packed % BLOCK_BYTES[kind]:
        raise ValueError('weight rows must contain whole nonempty GGUF blocks')
    k = packed // BLOCK_BYTES[kind]*256
    m = x.shape[0]
    if x.shape[1] != (n if transpose else k):
        raise ValueError('activation and weight dimensions do not match')
    dtype = x.dtype if output_dtype is None else output_dtype
    if dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError('output dtype must be fp16, bf16, or fp32')
    c = k if transpose else n
    if m == 0:
        return mx.zeros((0, c), dtype=dtype)
    bm, bn = choose_tile(m, c)
    small = bm == 1
    grid = (((c+bn-1)//bn)*128,
            m if small else (m+bm-1)//bm, 1)
    return _kernel(small, bm)[grid, (128, 1, 1)](
        x, w, template=[('T', dtype), ('S', x.dtype), ('F', 4 if kind == 'Q4_K' else 6), ('TRANS', transpose),
                        ('M', m), ('N', n), ('K', k)],
        output_shapes=[(m, c)], output_dtypes=[dtype])[0]


def matmul(x, w, kind='Q4_K', *, output_dtype=None):
    """x[M,K] @ W[N,K].T; default output dtype matches x, accumulation is fp32."""
    return _matmul(x, w, kind, False, output_dtype)


def transpose_matmul(dy, w, kind='Q4_K', *, output_dtype=None):
    """dy[M,N] @ W[N,K], reading packed W without materializing its transpose."""
    return _matmul(dy, w, kind, True, output_dtype)
