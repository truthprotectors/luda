"""LUDA benchmarks: matmul TFLOPS, memory bandwidth, all-reduce bus bandwidth."""

from __future__ import annotations

import time

import mlx.core as mx

from . import dist


def _time(fn, iters, budget_s: float = 2.0):
    """Mean seconds per call; stops early after budget_s so slow devices still finish."""
    fn()  # warm-up / JIT
    t0 = time.perf_counter()
    done = 0
    while done < iters:
        fn(); done += 1
        if time.perf_counter() - t0 > budget_s:
            break
    return (time.perf_counter() - t0) / done


def matmul(n: int = 4096, dtype=mx.bfloat16, iters: int = 20) -> dict:
    a = mx.random.normal((n, n)).astype(dtype)
    b = mx.random.normal((n, n)).astype(dtype)
    mx.eval(a, b)
    dt = _time(lambda: mx.eval(a @ b), iters)
    return {"op": "matmul", "n": n, "dtype": str(dtype), "ms": dt * 1e3, "TFLOPS": 2 * n**3 / dt / 1e12}


def bandwidth(mb: int = 1024, iters: int = 20) -> dict:
    x = mx.ones((mb * 1024 * 1024 // 4,), mx.float32)
    mx.eval(x)
    dt = _time(lambda: mx.eval(x * 1.0001), iters)
    return {"op": "copy-scale", "MB": mb, "GBps": 2 * x.nbytes / dt / 1e9}


def run_all(quick: bool = False) -> list[dict]:
    sizes = [1024, 2048] if quick else [2048, 4096, 8192]
    res = [matmul(n, dt) for n in sizes for dt in (mx.float16, mx.bfloat16, mx.float32)]
    res.append(bandwidth(256 if quick else 2048))
    if dist.world_size() > 1:
        for mb in ([8, 64] if quick else [8, 64, 256, 1024]):
            r = dist.allreduce_bandwidth(mb); r["op"] = "all_reduce"; res.append(r)
    return res
