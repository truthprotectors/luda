"""Tile bottleneck diagnostic: python -m luda.lublas.ablate.

Full is the production kernel. MMA-only initializes both buffers once, then
repeats that tile with the unchanged fragment/MMA loop and barriers. Staging-only
retains the production copies and barriers, consuming all staged values in a
checksum (which adds overhead). Timings are diagnostic and are not additive.
"""
import argparse
import platform
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--formats', nargs='+', choices=['Q4_K', 'Q6_K'], default=['Q4_K', 'Q6_K'])
    parser.add_argument('--m', nargs='+', type=int, default=[1, 8, 64, 256, 512, 1024, 2048])
    parser.add_argument('--k', type=int, default=4096)
    parser.add_argument('--n', type=int, default=4096)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    if min(args.m) < 1 or args.n < 1 or args.k < 256 or args.k % 256:
        parser.error('M must be positive, N must be positive, K must be a positive multiple of 256')
    if min(args.repeats, args.warmup) < 1:
        parser.error('repeats and warmup must be positive')

    import mlx.core as mx
    import numpy as np
    from importlib.metadata import version
    from luda.kernel import Kernel
    from .kernels import HEADER, _ablation_source, choose_tile, matmul, transpose_matmul
    from .reference import quantize
    if not mx.metal.is_available():
        parser.error('Metal GPU required')
    mx.set_default_device(mx.gpu)
    print(f'# {platform.platform()}, MLX={version("mlx")}, device={mx.metal.device_info()}')
    print(f'# dtype={args.dtype}, K={args.k}, N={args.n}; synchronized median; quiet GPU required')
    print('# MMA-only includes initial staging; staging-only includes checksum overhead; times are not additive')
    print('format,M,direction,mode,tile,ms,effective_TFLOPS')
    dtype = getattr(mx, args.dtype)
    rng = np.random.default_rng(13)
    weights = rng.normal(0, 0.02, (args.n, args.k)).astype('f')
    variants = {(mode, bm): Kernel('lublas_ablate_'+mode.replace('-', '_')+f'_{bm}', ['x', 'w'], ['out'],
                            _ablation_source(mode, bm), header=HEADER)
                for mode in ['mma-only', 'staging-only'] for bm in (32, 64)}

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

    for kind in args.formats:
        raw = mx.array(quantize(weights, kind))
        mx.eval(raw)
        for m in args.m:
            for trans, direction in [(False, 'fwd'), (True, 'dX')]:
                r, c = (args.n, args.k) if trans else (args.k, args.n)
                x = mx.array(rng.normal(size=(m, r)).astype('f')).astype(dtype)
                mx.eval(x)
                bm, bn = choose_tile(m, c)
                gx, gy = (c+bn-1)//bn, (m+bm-1)//bm
                tile = "gemv-4rows" if bm == 1 else f"{bm}x{bn}"
                # GEMV has no MMA/staged-tile loop to ablate.
                for mode in (['full'] if bm == 1 else ['full', 'mma-only', 'staging-only']):
                    def run():
                        if mode == 'full':
                            fn = transpose_matmul if trans else matmul
                            return fn(x, raw, kind, output_dtype=mx.float32)
                        shape = (gx*gy*128,) if mode == 'staging-only' else (m, c)
                        return variants[mode, bm][(gx*128, gy, 1), (128, 1, 1)](
                            x, raw, template=[('T', mx.float32), ('S', dtype),
                                              ('F', 4 if kind == 'Q4_K' else 6), ('TRANS', trans),
                                              ('M', m), ('N', args.n), ('K', args.k)],
                            output_shapes=[shape], output_dtypes=[mx.float32])[0]
                    seconds = timing(run)
                    # Staging performs no matrix arithmetic; this is a work-equivalent rate.
                    rate = 2*m*args.n*args.k/seconds/1e12
                    print(f'{kind},{m},{direction},{mode},{tile},{seconds*1000:.4f},{rate:.4f}', flush=True)


if __name__ == '__main__':
    main()
