"""Quiet-GPU benchmark: python -m luda.lublas.bench --repeats 10.

Times include dispatch and synchronization, exclude compilation/warmup and CPU
quantization. Dense materialization is included in the dequantize+matmul baseline.
Affine QMM uses a separately quantized approximation of the same dense weights.
"""
import argparse
import statistics
import time
import numpy as np


def mlx_dequantize(raw, kind):
    """MLX array-op GGUF decoder for the materialize+matmul benchmark only."""
    import mlx.core as mx
    from .reference import BLOCK_BYTES
    n, packed = raw.shape
    size = BLOCK_BYTES[kind]
    b = raw.reshape(-1, size)
    def half(off):
        return mx.contiguous(b[:, off:off+2]).view(mx.float16).astype(mx.float32)
    i = mx.arange(256)
    if kind == 'Q4_K':
        g = i//32
        s = b[:, 4:16].astype(mx.uint32)
        # Clip unused branches so every gather is in range.
        sc = mx.where(g < 4, s[:, g] & 63,
                      (s[:, mx.minimum(g+4, 11)] & 15) | ((s[:, mx.maximum(g, 4)-4] >> 6) << 4))
        mn = mx.where(g < 4, s[:, g+4] & 63,
                      (s[:, g+4] >> 4) | ((s[:, g] >> 6) << 4))
        q = (b[:, 16+(g//2)*32+i%32].astype(mx.uint32) >> (4*(g%2))) & 15
        out = (half(0)*sc.astype(mx.float32))*q.astype(mx.float32)-half(2)*mn.astype(mx.float32)
    else:
        h, j = i//128, i%128
        lane, quarter = j%32, j//32
        lo = (b[:, h*64+lane+(quarter%2)*32].astype(mx.uint32) >> (4*(quarter//2))) & 15
        hi = (b[:, 128+h*32+lane].astype(mx.uint32) >> (2*quarter)) & 3
        q = (lo | (hi << 4)).astype(mx.int32)-32
        sc = b[:, 192+i//16].view(mx.int8).astype(mx.float32)
        out = (half(208)*sc)*q.astype(mx.float32)
    return out.reshape(n, packed//size*256)


def main():
    import mlx.core as mx
    from . import quantize, dequantize, matmul, transpose_matmul
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1:
        parser.error('repeats and warmup must be positive')
    if not mx.metal.is_available():
        parser.error('Metal GPU required')
    mx.set_default_device(mx.gpu)
    dtype = getattr(mx, args.dtype)
    k = n = 4096
    rng = np.random.default_rng(13)
    weights = rng.normal(0, 0.02, (n, k)).astype('f')
    print(f'dtype={args.dtype}, K=N=4096; median synchronized wall time; quiet GPU required')
    print('format,M,operation,ms,effective_TFLOPS')
    def timing(fn):
        for _ in range(args.warmup):
            mx.eval(fn())
        samples = []
        for _ in range(args.repeats):
            mx.synchronize()
            start = time.perf_counter()
            mx.eval(fn())
            mx.synchronize()
            samples.append(time.perf_counter()-start)
        return statistics.median(samples)
    for kind in ['Q4_K', 'Q6_K']:
        raw_np = quantize(weights, kind)
        raw = mx.array(raw_np)
        dense = mx.array(dequantize(raw_np, kind))
        decoded = mlx_dequantize(raw, kind)
        mx.eval(decoded, dense)
        np.testing.assert_allclose(np.array(decoded), np.array(dense), rtol=1e-6, atol=1e-7)
        # MLX dequantize only understands affine packing. Use explicit GGUF
        # array ops above for a like-for-like GGUF materialization baseline.
        dense_typed = dense.astype(dtype)
        affine = mx.quantize(dense_typed, group_size=64, bits=4)
        mx.eval(raw, affine, dense_typed)
        for m in [1, 8, 16, 512, 1024, 2048]:
            x = mx.random.normal((m, k)).astype(dtype)
            dy = mx.random.normal((m, n)).astype(dtype)
            mx.eval(x, dy)
            cases = {
                'direct_forward': lambda: matmul(x, raw, kind),
                'gguf_dequantize+matmul': lambda: x @ mlx_dequantize(raw, kind).astype(dtype).T,
                'affine_quantized_matmul': lambda: mx.quantized_matmul(x, *affine, transpose=True, group_size=64, bits=4),
                'affine_mx.dequantize+matmul': lambda: x @ mx.dequantize(*affine, group_size=64, bits=4).T,
                'dense_cached': lambda: x @ dense_typed.T,
                'direct_backward': lambda: transpose_matmul(dy, raw, kind),
                'affine_quantized_backward': lambda: mx.quantized_matmul(dy, *affine, transpose=False, group_size=64, bits=4),
                'dense_cached_backward': lambda: dy @ dense_typed,
                'gguf_dequantize+backward': lambda: dy @ mlx_dequantize(raw, kind).astype(dtype),
            }
            for name, fn in cases.items():
                seconds = timing(fn)
                print(f'{kind},{m},{name},{seconds*1000:.4f},{2*m*n*k/seconds/1e12:.4f}', flush=True)


if __name__ == '__main__':
    main()
