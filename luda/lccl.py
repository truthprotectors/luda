"""Blocking, host-buffer LCCL bindings. Build first with ``./lccl/build.sh``.

NumPy float32/float16 arrays are passed directly, without a staging copy. BF16
uses uint16 arrays holding raw BF16 bits (pass dtype="bf16"). MLX is optional.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import sys
import threading

import numpy as np


class LCCLError(RuntimeError):
    pass


_LIB = None
_DTYPES = {"f32": 0, "f16": 1, "bf16": 2}
_OPS = {"sum": 0, "avg": 1, "mean": 1, "max": 2}


def _library():
    global _LIB
    if _LIB is not None:
        return _LIB
    suffix = "dylib" if sys.platform == "darwin" else "so"
    path = os.environ.get("LUDA_LCCL_LIBRARY", str(Path(__file__).resolve().parents[1] / "lccl" / f"liblccl.{suffix}"))
    try:
        lib = ct.CDLL(path)
    except OSError as exc:
        raise LCCLError(f"Cannot load {path}; run ./lccl/build.sh") from exc
    p, z, i = ct.c_void_p, ct.c_size_t, ct.c_int
    signatures = {
        "lcclCommInitRank": [ct.POINTER(p), i, i, ct.c_char_p, ct.c_char_p],
        "lcclCommDestroy": [p], "lcclBarrier": [p],
        "lcclAllReduce": [p, p, z, i, i, p],
        "lcclReduceScatter": [p, p, z, i, i, p],
        "lcclAllGather": [p, p, z, i, p],
        "lcclBroadcast": [p, p, z, i, i, p],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, i
    lib.lcclGetErrorString.argtypes = [i]
    lib.lcclGetErrorString.restype = ct.c_char_p
    _LIB = lib
    return lib


def _check(code):
    if code:
        raise LCCLError(_library().lcclGetErrorString(code).decode())


def _host(x, dtype=None):
    restore = lambda a: a
    if not isinstance(x, np.ndarray):
        import mlx.core as mx
        if not isinstance(x, mx.array):
            raise TypeError("LCCL expects a numpy.ndarray or mx.array")
        original_dtype = x.dtype
        mx.eval(x)
        # MLX -> NumPy may copy; no private MLX pointer/ownership assumptions.
        # NumPy has no built-in BF16, so preserve BF16 bits via a uint16 view.
        if x.dtype == mx.bfloat16:
            x = np.asarray(x.view(mx.uint16))
            dtype = "bf16"
            restore = lambda a: mx.array(a).view(mx.bfloat16)
        else:
            x = np.asarray(x)
            restore = lambda a: mx.array(a, dtype=original_dtype)
    if not x.flags.c_contiguous or not x.flags.aligned or not x.dtype.isnative:
        raise ValueError("LCCL requires aligned, native-endian, C-contiguous arrays")
    inferred = {np.dtype("float32"): "f32", np.dtype("float16"): "f16", np.dtype("uint16"): "bf16"}.get(x.dtype)
    dtype = dtype or inferred
    if dtype not in _DTYPES or dtype != inferred:
        raise TypeError("Supported storage: float32, float16, uint16 (raw bf16)")
    return x, _DTYPES[dtype], restore


class Comm:
    def __init__(self, nranks=1, rank=0, mesh=None, bootstrap="127.0.0.1:5555"):
        self.nranks, self.rank = int(nranks), int(rank)
        self._handle = ct.c_void_p()
        self._lock = threading.RLock()
        self._lib = _library()
        _check(self._lib.lcclCommInitRank(ct.byref(self._handle), self.nranks, self.rank,
                                       os.fsencode(mesh) if mesh else None, bootstrap.encode()))

    @classmethod
    def from_env(cls):
        mesh = os.environ.get("LUDA_LCCL_MESH")
        size = os.environ.get("MLX_WORLD_SIZE") or os.environ.get("WORLD_SIZE")
        if size is None and mesh:
            import json
            with open(mesh) as f:
                size = len(json.load(f)["links"])
        return cls(int(size or 1), int(os.environ.get("MLX_RANK", "0")), mesh,
                   os.environ.get("LUDA_LCCL_BOOTSTRAP", "127.0.0.1:5555"))

    def _invoke(self, name, *args):
        with self._lock:
            if not self._handle:
                raise LCCLError("communicator is closed")
            _check(getattr(self._lib, name)(*args, self._handle))

    def _collective(self, name, x, op=None, root=None, dtype=None, out=None):
        a, dt, restore = _host(x, dtype)
        count = a.size
        shape = a.shape
        if name == "lcclAllGather":
            shape = (self.nranks,) if a.ndim == 0 else (a.shape[0] * self.nranks, *a.shape[1:])
        elif name == "lcclReduceScatter":
            if count % self.nranks:
                raise ValueError("reduce_scatter input size must be divisible by nranks")
            count //= self.nranks
            shape = (count,)
        if out is None:
            result = np.empty(shape, dtype=a.dtype)
        else:
            result, out_dt, _ = _host(out, dtype)
            if not isinstance(out, np.ndarray) or out_dt != dt or result.shape != shape or not result.flags.writeable:
                raise ValueError("out must be a writable NumPy array of the expected shape/dtype")
            if np.shares_memory(a, result) and a.ctypes.data != result.ctypes.data:
                raise ValueError("partial overlap is unsupported")
        args = [ct.c_void_p(a.ctypes.data), ct.c_void_p(result.ctypes.data), count, dt]
        if op is not None:
            if op not in _OPS:
                raise ValueError(op)
            args.append(_OPS[op])
        if root is not None:
            args.append(root)
        self._invoke(name, *args)
        return restore(result)

    def all_reduce(self, x, op="sum", *, dtype=None, out=None):
        return self._collective("lcclAllReduce", x, op=op, dtype=dtype, out=out)

    def all_gather(self, x, *, dtype=None, out=None):
        return self._collective("lcclAllGather", x, dtype=dtype, out=out)

    def reduce_scatter(self, x, op="sum", *, dtype=None, out=None):
        """Return a flat shard; input must contain nranks * recvcount elements."""
        return self._collective("lcclReduceScatter", x, op=op, dtype=dtype, out=out)

    def broadcast(self, x, root=0, *, dtype=None, out=None):
        return self._collective("lcclBroadcast", x, root=root, dtype=dtype, out=out)

    def barrier(self):
        self._invoke("lcclBarrier")

    def close(self):
        with self._lock:
            if self._handle:
                _check(self._lib.lcclCommDestroy(self._handle))
                self._handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()


_ENV_COMM = None
_ENV_LOCK = threading.Lock()


def env_comm():
    """One communicator for the opt-in luda.dist paths."""
    global _ENV_COMM
    with _ENV_LOCK:
        if _ENV_COMM is None:
            _ENV_COMM = Comm.from_env()
        return _ENV_COMM
