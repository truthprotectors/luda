"""LUDA collectives: the NCCL of LUDA.

Backends (via mx.distributed): "ring" (TCP, works over Thunderbolt IP or LAN),
"jaccl" (RDMA over Thunderbolt 5, macOS 26.2+, needs rdma_ctl enabled), "mpi".
"""

from __future__ import annotations

import os
import time

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten, tree_map

_GROUP = None

# Collectives run on the CPU stream by default. On a GPU stream the command buffer
# waits on the network and macOS kills it after a few seconds (kIOGPUCommandBufferCallbackErrorTimeout,
# seen on the 4-Mac Tailscale ring 2026-12-07). Unified memory: no copy either way.
COMM_STREAM = mx.cpu if os.environ.get("LUDA_COMM_STREAM", "cpu") == "cpu" else None


class _EnvGroup:
    """Rank/size from the environment. With LUDA_COLLECTIVES=lccl every collective goes through LCCL, so ranks
    need no mx.distributed ring - and no long-lived ssh session from a launcher (`luda launch --detached`)."""

    def __init__(self, rank: int, size: int):
        self._rank, self._size = rank, size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


def init(backend: str | None = None, strict: bool = False):
    """Join the LUDA process group. Single process -> world of size 1."""
    global _GROUP
    if _GROUP is None:
        if os.environ.get("LUDA_COLLECTIVES") == "lccl" and "MLX_RANK" in os.environ:
            _GROUP = _EnvGroup(int(os.environ["MLX_RANK"]),
                               int(os.environ.get("MLX_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))))
            return _GROUP
        backend = backend or os.environ.get("LUDA_BACKEND", "any")
        _GROUP = mx.distributed.init(strict=strict, backend=backend)
    return _GROUP


def group():
    return _GROUP if _GROUP is not None else init()


def rank() -> int:
    return group().rank()


def world_size() -> int:
    return group().size()


def is_main() -> bool:
    return rank() == 0


def _comm(fn):
    """Run a collective (and its small pre/post ops) on the comm stream and finish it
    before returning, so no GPU command buffer ever waits on the network."""
    if COMM_STREAM is None:
        return fn()
    with mx.stream(COMM_STREAM):
        out = fn()
    mx.eval(out)
    return out


def all_reduce(x: mx.array, op: str = "sum") -> mx.array:
    if os.environ.get("LUDA_COLLECTIVES") == "lccl":
        from .lccl import env_comm
        if op == "min":
            return -env_comm().all_reduce(-x, "max")
        return env_comm().all_reduce(x, op)
    g = group()
    if g.size() == 1:
        return x
    if op == "sum":
        return _comm(lambda: mx.distributed.all_sum(x, group=g))
    if op == "mean":
        return _comm(lambda: mx.distributed.all_sum(x, group=g) / g.size())
    if op == "max":
        return _comm(lambda: mx.distributed.all_max(x, group=g))
    if op == "min":
        return _comm(lambda: mx.distributed.all_min(x, group=g))
    raise ValueError(op)


def all_gather(x: mx.array) -> mx.array:
    if os.environ.get("LUDA_COLLECTIVES") == "lccl":
        from .lccl import env_comm
        return env_comm().all_gather(x)
    g = group()
    return x if g.size() == 1 else _comm(lambda: mx.distributed.all_gather(x, group=g))


def reduce_scatter(x: mx.array, op: str = "mean") -> mx.array:
    """Reduce a flat vector and scatter contiguous shards: rank r receives the reduced
    slice [r*len/world, (r+1)*len/world) (ZeRO-2 style; mean = sum/world)."""
    if os.environ.get("LUDA_COLLECTIVES") == "lccl":
        from .lccl import env_comm
        return env_comm().reduce_scatter(x, op)
    g = group()
    if g.size() == 1:
        return x
    red = _comm(lambda: mx.distributed.all_sum(x, group=g))
    if op in ("avg", "mean"):
        red = red / g.size()
    elif op != "sum":
        raise ValueError(op)
    n = red.shape[0] // g.size()
    return red[g.rank() * n:(g.rank() + 1) * n]


def barrier() -> None:
    mx.eval(all_reduce(mx.array(0.0)))


def broadcast_tree(tree, src: int = 0):
    """Make every rank hold src's values (zero elsewhere + all_sum)."""
    if os.environ.get("LUDA_COLLECTIVES") == "lccl":
        from .lccl import env_comm
        return tree_map(lambda x: env_comm().broadcast(x, src), tree)
    g = group()
    if g.size() == 1:
        return tree
    me = g.rank()

    def b(x):
        y = x if me == src else mx.zeros_like(x)
        return mx.distributed.all_sum(y, group=g)

    return _comm(lambda: tree_map(b, tree))


def average_gradients(grads, bucket_bytes: int = 32 * 1024 * 1024, comm_dtype=None):
    """Bucketed gradient all-reduce (mean). Few large messages beat many small
    ones on Thunderbolt. comm_dtype=mx.bfloat16 halves bytes on the wire."""
    use_lccl = os.environ.get("LUDA_COLLECTIVES") == "lccl"
    if use_lccl:
        from .lccl import env_comm
        lccl = env_comm()
        n = lccl.nranks
    else:
        g = group()
        n = g.size()
    if n == 1:
        return grads
    flat = tree_flatten(grads)
    out = []
    bucket, size = [], 0

    def flush():
        nonlocal bucket, size
        if not bucket:
            return
        dt = comm_dtype or bucket[0][1].dtype

        def reduce_bucket():
            cat = mx.concatenate([v.reshape(-1).astype(dt) for _, v in bucket])
            if use_lccl:
                return lccl.all_reduce(cat, "mean")
            return mx.distributed.all_sum(cat, group=g) / n

        red = _comm(reduce_bucket)
        off = 0
        for k, v in bucket:
            out.append((k, red[off : off + v.size].reshape(v.shape).astype(v.dtype)))
            off += v.size
        bucket, size = [], 0

    for k, v in flat:
        # keep each bucket a single dtype
        if bucket and (bucket[0][1].dtype != v.dtype or size + v.nbytes > bucket_bytes):
            flush()
        bucket.append((k, v))
        size += v.nbytes
    flush()
    return tree_unflatten(out)


def allreduce_bandwidth(mb: int = 256, iters: int = 10, dtype=mx.float32) -> dict:
    """Bus bandwidth like nccl-tests: busbw = algbw * 2(n-1)/n."""
    n = world_size()
    x = mx.ones((mb * 1024 * 1024 // 4,), dtype=dtype)
    mx.eval(all_reduce(x))  # warm-up
    t0 = time.perf_counter()
    for _ in range(iters):
        x = all_reduce(x, "mean")
    dt = (time.perf_counter() - t0) / iters
    algbw = x.nbytes / dt / 1e9
    return {"world": n, "MB": mb, "sec": dt, "algbw_GBps": algbw,
            "busbw_GBps": algbw * (2 * (n - 1) / n if n > 1 else 1)}
