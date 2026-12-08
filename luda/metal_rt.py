"""LUDA Metal runtime prototype (Python, PyObjC): run ludacc-compiled CUDA kernels on the Apple GPU.

This is the Python stand-in for libluda (layer 4/5): module load, function lookup, CUDA-style
launch with arguments in CUDA order, shared-storage buffers, GPU timing from command-buffer
timestamps. libluda (Objective-C++) will replace it behind the same shape.

    from luda import metal_rt
    mod = metal_rt.load_cu("saxpy.cu")              # ludacc -> MSL -> Metal runtime compiler
    k = mod["saxpy"]
    k[(n // 256,), (256,)](x, 2.0, y, n)            # numpy arrays; y updated in place
    print(k.last_gpu_ms)

Dynamic shared memory uses `k[grid, block, shared_bytes](...)`; the runtime rounds
the allocation to 16 bytes and binds threadgroup memory at index 0.

Requires macOS + `pip install pyobjc-framework-Metal`.
"""

from __future__ import annotations

import json
import operator
import struct
from pathlib import Path

import numpy as np

_FMT = {"float": "f", "uint": "I", "unsigned": "I", "unsigned int": "I", "int": "i", "half": "e",
        "float4": "4f", "short": "h", "ushort": "H", "char": "b", "uchar": "B", "bool": "?"}
_NP = {"float": np.float32, "half": np.float16, "int": np.int32, "uint": np.uint32,
       "unsigned": np.uint32, "unsigned int": np.uint32, "float4": np.float32, "uchar": np.uint8,
       "char": np.int8, "short": np.int16, "ushort": np.uint16}

_dev = _queue = None


def device():
    global _dev, _queue
    if _dev is None:
        import Metal
        _dev = Metal.MTLCreateSystemDefaultDevice()
        if _dev is None:
            raise RuntimeError("no Metal device (LUDA metal_rt needs Apple Silicon macOS)")
        _queue = _dev.newCommandQueue()
    return _dev


def _pad3(t):
    t = tuple(operator.index(x) for x in (t if isinstance(t, (tuple, list)) else (t,)))
    if not 1 <= len(t) <= 3 or any(x <= 0 for x in t):
        raise ValueError("launch dimensions must contain one to three positive integers")
    return (t + (1, 1, 1))[:3]


def pack_scalars(sb: dict, values: dict) -> bytes:
    buf = bytearray(sb["size"])
    for f in sb["fields"]:
        fmt = _FMT.get(f["type"])
        if fmt is None:
            raise TypeError(f"scalar type {f['type']} not supported by metal_rt yet")
        v = values[f["name"]]
        vals = tuple(v) if fmt.startswith("4") else (v,)
        struct.pack_into("<" + fmt, buf, f["offset"], *vals)
    return bytes(buf)


class Kernel:
    def __init__(self, module: "Module", abi: dict):
        import Metal
        self.abi, self.name = abi, abi["entry"]
        fn = module.lib.newFunctionWithName_(self.name)
        if fn is None:
            raise KeyError(self.name)
        pso, err = device().newComputePipelineStateWithFunction_error_(fn, None)
        if pso is None:
            raise RuntimeError(f"pipeline {self.name}: {err}")
        self.pso, self._Metal = pso, Metal
        self.max_threads = pso.maxTotalThreadsPerThreadgroup()
        self.simd_width = pso.threadExecutionWidth()
        required = abi.get("required_simd_width")
        if required is not None and self.simd_width != required:
            raise ValueError(f"{self.name}: requires SIMD width {required}, got {self.simd_width}")
        self.last_gpu_ms = None
        order = [(p["argument_index"], "ptr", p) for p in abi["pointers"]]
        sb = abi.get("scalar_buffer")
        if sb:
            order += [(f["argument_index"], "scalar", f) for f in sb["fields"]]
        self.args = [x[1:] for x in sorted(order, key=lambda x: x[0])]

    def __getitem__(self, launch):
        if len(launch) not in (2, 3):
            raise ValueError("launch expects grid, block[, shared_bytes]")
        grid, block = _pad3(launch[0]), _pad3(launch[1])
        shared_bytes = launch[2] if len(launch) == 3 else 0
        return lambda *a: self.launch(grid, block, *a, shared_bytes=shared_bytes)

    def launch(self, grid, block, *args, shared_bytes=0):
        """grid = number of BLOCKS (CUDA semantics), block = threads per block."""
        grid, block = _pad3(grid), _pad3(block)
        shared_bytes = operator.index(shared_bytes)
        if shared_bytes < 0:
            raise ValueError("shared_bytes must be nonnegative")
        dynamic = self.abi.get("dynamic_shared_alignment")
        if dynamic and shared_bytes == 0:
            raise ValueError(f"{self.name}: dynamic shared memory requires positive shared_bytes")
        if not dynamic and shared_bytes:
            raise ValueError(f"{self.name}: kernel has no dynamic shared memory")
        rounded_shared = (shared_bytes + 15) // 16 * 16
        if self.abi.get("required_simd_width"):
            if self.simd_width != 32 or block[1:] != (1, 1) or block[0] % 32:
                raise ValueError(f"{self.name}: warp operations require SIMD width 32 and 1D blocks divisible by 32")
        M = self._Metal
        if len(args) != len(self.args):
            raise TypeError(f"{self.name} takes {len(self.args)} arguments, got {len(args)}")
        if block[0] * block[1] * block[2] > self.max_threads:
            raise ValueError(f"{self.name}: block {block} exceeds {self.max_threads} threads")
        dev = device()
        if self.pso.staticThreadgroupMemoryLength() + rounded_shared > dev.maxThreadgroupMemoryLength():
            raise ValueError(f"{self.name}: threadgroup memory exceeds device limit")
        cb = _queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.pso)
        if dynamic:
            enc.setThreadgroupMemoryLength_atIndex_(rounded_shared, 0)
        writes, scalars, buffers = [], {}, []
        for (kind, meta), val in zip(self.args, args):
            if kind == "scalar":
                scalars[meta["name"]] = val
                continue
            arr = np.ascontiguousarray(val)
            want = _NP.get(meta["type"])
            if want is not None and arr.dtype != want:
                raise TypeError(f"{self.name}.{meta['name']}: expected {np.dtype(want)}, got {arr.dtype}")
            buf = dev.newBufferWithBytes_length_options_(arr.tobytes(), max(arr.nbytes, 4),
                                                        M.MTLResourceStorageModeShared)
            buffers.append(buf)  # Retain read-only buffers through command completion too.
            enc.setBuffer_offset_atIndex_(buf, 0, meta["buffer"])
            if meta["access"] != "read":
                writes.append((val, buf, arr))
        sb = self.abi.get("scalar_buffer")
        if sb:
            data = pack_scalars(sb, scalars)
            enc.setBytes_length_atIndex_(data, len(data), sb["buffer"])
        enc.dispatchThreadgroups_threadsPerThreadgroup_(M.MTLSizeMake(*grid), M.MTLSizeMake(*block))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if cb.status() != M.MTLCommandBufferStatusCompleted:
            raise RuntimeError(f"{self.name} failed: {cb.error()}")
        self.last_gpu_ms = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3
        for val, buf, arr in writes:  # copy results back into the caller's numpy arrays
            out = np.frombuffer(buf.contents().as_buffer(arr.nbytes), dtype=arr.dtype).reshape(arr.shape)
            np.copyto(val, out)
        return self.last_gpu_ms


class Module:
    def __init__(self, msl: str, abi: dict):
        lib, err = device().newLibraryWithSource_options_error_(msl, None, None)
        if lib is None:
            raise RuntimeError(f"Metal compile failed:\n{err}")
        self.lib, self.msl, self.abi = lib, msl, abi
        self.kernels = {k["entry"]: Kernel(self, k) for k in abi["kernels"]}

    def __getitem__(self, name) -> Kernel:
        return self.kernels[name]


def load_cu(path) -> Module:
    from .ludacc import compile_file
    msl, abi = compile_file(Path(path))
    return Module(msl, json.loads(abi))
