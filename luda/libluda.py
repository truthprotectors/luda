"""ctypes runtime for libluda (no PyObjC dependency).

NumPy launches match metal_rt and synchronously copy results back. For batching,
use Buffer arguments and Kernel.enqueue(..., stream=stream), then synchronize.
Stream 0 is independent of explicit streams; order them with Event.record/wait.
"""
from __future__ import annotations

import ctypes as C
import json
import operator
import os
from pathlib import Path
import struct
import threading

import numpy as np

LIBRARY_PATH = Path(__file__).resolve().parent.parent / 'libluda' / 'libluda.dylib'
_FMT = {'float': 'f', 'uint': 'I', 'unsigned': 'I', 'unsigned int': 'I', 'int': 'i',
        'half': 'e', 'float4': '4f', 'short': 'h', 'ushort': 'H', 'char': 'b',
        'uchar': 'B', 'bool': '?'}
_NP = {'float': np.float32, 'half': np.float16, 'int': np.int32, 'uint': np.uint32,
       'unsigned': np.uint32, 'unsigned int': np.uint32, 'float4': np.float32,
       'uchar': np.uint8, 'char': np.int8, 'short': np.int16, 'ushort': np.uint16}
NOT_READY = -13
PROFILING_DISABLED = -8


class LudaError(RuntimeError):
    def __init__(self, code, text):
        self.code = code
        super().__init__(text)


class Dim3(C.Structure):
    _fields_ = [('x', C.c_uint32), ('y', C.c_uint32), ('z', C.c_uint32)]


class ArgInfo(C.Structure):
    _fields_ = [('name', C.c_char_p), ('kind', C.c_int), ('ordinal', C.c_uint32),
                ('bindIndex', C.c_uint32), ('align', C.c_uint32),
                ('size', C.c_size_t), ('offset', C.c_size_t)]


_lib = None
_ctx = C.c_void_p()
_dev = C.c_void_p()
_init_lock = threading.Lock()


def _check(code):
    if code:
        text = C.c_char_p()
        _lib.luGetErrorString(code, C.byref(text))
        raise LudaError(code, text.value.decode())


def _api():
    global _lib
    with _init_lock:
        if _lib is None:
            lib = C.CDLL(os.environ.get('LUDA_LIBRARY', str(LIBRARY_PATH)))
            H, U, Z, P = C.c_void_p, C.c_uint32, C.c_size_t, C.POINTER
            signatures = {
                'luInit': [U], 'luGetErrorString': [C.c_int, P(C.c_char_p)],
                'luDeviceGetCount': [P(C.c_int)], 'luDeviceGet': [P(H), C.c_int],
                'luDeviceGetName': [P(C.c_char_p), H],
                'luDeviceGetAttribute': [P(C.c_int), C.c_int, H],
                'luCtxCreate': [P(H), U, H], 'luCtxDestroy': [H],
                'luCtxSetCurrent': [H], 'luCtxGetCurrent': [P(H)],
                'luModuleLoadData': [P(H), C.c_char_p, C.c_char_p],
                'luModuleLoad': [P(H), C.c_char_p], 'luModuleUnload': [H],
                'luModuleGetFunction': [P(H), H, C.c_char_p],
                'luFunctionGetArgInfo': [P(P(ArgInfo)), P(U), H],
                'luFunctionDestroy': [H], 'luMemAlloc': [P(C.c_uint64), Z],
                'luMemFree': [C.c_uint64], 'luMemcpy': [H, H, Z, C.c_int, H],
                'luMemsetD8': [C.c_uint64, C.c_uint8, Z, H],
                'luMemGetInfo': [P(Z), P(Z)],
                'luLaunchKernel': [H, Dim3, Dim3, Z, H, P(H)],
                'luStreamCreate': [P(H)], 'luStreamSynchronize': [H],
                'luStreamQuery': [H], 'luStreamDestroy': [H],
                'luStreamWaitEvent': [H, H, U],
                'luStreamAddCallback': [H, H, H],
                'luEventCreate': [P(H)], 'luEventDestroy': [H],
                'luEventRecord': [H, H], 'luEventSynchronize': [H],
                'luEventQuery': [H], 'luEventElapsedTime': [P(C.c_float), H, H],
                'luDebugGetCommandBufferCount': [P(C.c_uint64)],
            }
            for name, args in signatures.items():
                fn = getattr(lib, name)
                fn.argtypes, fn.restype = args, C.c_int
            _lib = lib
            try:
                _check(lib.luInit(0))
                _check(lib.luDeviceGet(C.byref(_dev), 0))
                _check(lib.luCtxCreate(C.byref(_ctx), 0, _dev))
            except Exception:
                _lib = None
                raise
    _check(_lib.luCtxSetCurrent(_ctx))
    return _lib


def _pad3(value):
    dims = tuple(operator.index(x) for x in (value if isinstance(value, (tuple, list)) else (value,)))
    if not 1 <= len(dims) <= 3 or any(x <= 0 or x > 0xffffffff for x in dims):
        raise ValueError('launch dimensions must contain one to three positive uint32 integers')
    return (dims + (1, 1, 1))[:3]


def _stream(stream):
    if stream is None:
        return None
    stream._require_open()
    return stream.handle


def _query(code):
    if code == NOT_READY:
        return False
    _check(code)
    return True


class _Resource:
    def _require_open(self):
        if self._closed:
            raise ValueError(f'{type(self).__name__} is closed')

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class Stream(_Resource):
    def __init__(self):
        self.handle = C.c_void_p()
        self._closed = True
        _check(_api().luStreamCreate(C.byref(self.handle)))
        self._closed = False

    def synchronize(self):
        self._require_open()
        _check(_api().luStreamSynchronize(self.handle))

    def query(self):
        self._require_open()
        return _query(_api().luStreamQuery(self.handle))

    def wait_event(self, event):
        self._require_open()
        event._require_open()
        _check(_api().luStreamWaitEvent(self.handle, event.handle, 0))

    def close(self):
        if not self._closed:
            _check(_api().luStreamDestroy(self.handle))
            self._closed = True


class Event(_Resource):
    def __init__(self):
        self.handle = C.c_void_p()
        self._closed = True
        _check(_api().luEventCreate(C.byref(self.handle)))
        self._closed = False

    def record(self, stream=None):
        self._require_open()
        _check(_api().luEventRecord(self.handle, _stream(stream)))
        return self

    def synchronize(self):
        self._require_open()
        _check(_api().luEventSynchronize(self.handle))
        return self

    def query(self):
        self._require_open()
        return _query(_api().luEventQuery(self.handle))

    def elapsed_time(self, end):
        self._require_open()
        end._require_open()
        ms = C.c_float()
        _check(_api().luEventElapsedTime(C.byref(ms), self.handle, end.handle))
        return ms.value

    def close(self):
        if not self._closed:
            _check(_api().luEventDestroy(self.handle))
            self._closed = True


class Buffer(_Resource):
    """Persistent shared allocation. A view retains its parent and supports byte offsets."""
    def __init__(self, nbytes):
        self._closed = True
        self._parent = None
        self.nbytes = operator.index(nbytes)
        if self.nbytes <= 0:
            raise ValueError('nbytes must be positive')
        ptr = C.c_uint64()
        _check(_api().luMemAlloc(C.byref(ptr), self.nbytes))
        self.ptr = ptr.value
        self._closed = False

    def _require_open(self):
        super()._require_open()
        if self._parent is not None:
            self._parent._require_open()

    @classmethod
    def from_numpy(cls, array, stream=None):
        arr = np.ascontiguousarray(array)
        out = cls(max(arr.nbytes, 4))
        out.copy_from(arr, stream)
        return out

    def view(self, offset, nbytes=None):
        self._require_open()
        offset = operator.index(offset)
        nbytes = self.nbytes - offset if nbytes is None else operator.index(nbytes)
        if offset < 0 or nbytes <= 0 or offset + nbytes > self.nbytes:
            raise ValueError('view outside allocation')
        out = object.__new__(Buffer)
        out.ptr, out.nbytes, out._parent, out._closed = self.ptr + offset, nbytes, self, False
        return out

    def copy_from(self, array, stream=None):
        self._require_open()
        arr = np.ascontiguousarray(array)
        if arr.nbytes > self.nbytes:
            raise ValueError('copy exceeds buffer')
        _check(_api().luMemcpy(self.ptr, arr.ctypes.data, arr.nbytes, 1, _stream(stream)))

    def copy_to(self, array, stream=None):
        self._require_open()
        if not isinstance(array, np.ndarray) or not array.flags.writeable:
            raise TypeError('destination must be a writable numpy array')
        if array.nbytes > self.nbytes:
            raise ValueError('copy exceeds buffer')
        tmp = np.empty(array.shape, array.dtype)
        _check(_api().luMemcpy(tmp.ctypes.data, self.ptr, tmp.nbytes, 2, _stream(stream)))
        np.copyto(array, tmp)
        return array

    def memset(self, value=0, stream=None):
        self._require_open()
        _check(_api().luMemsetD8(self.ptr, value, self.nbytes, _stream(stream)))

    def close(self):
        if not self._closed:
            if self._parent is None:
                _check(_api().luMemFree(self.ptr))
            self._closed = True


class _Device:
    def maxThreadgroupMemoryLength(self):
        out = C.c_int()
        _check(_api().luDeviceGetAttribute(C.byref(out), 10, _dev))
        return out.value


def device():
    _api()
    return _Device()


def synchronize(stream=None):
    _check(_api().luStreamSynchronize(_stream(stream)))


def debug_command_buffer_count():
    count = C.c_uint64()
    _check(_api().luDebugGetCommandBufferCount(C.byref(count)))
    return count.value


def pack_scalars(sb, values):
    buf = bytearray(sb['size'])
    for f in sb['fields']:
        fmt = _FMT[f['type']]
        value = values[f['name']]
        struct.pack_into('<' + fmt, buf, f['offset'], *(tuple(value) if fmt == '4f' else (value,)))
    return bytes(buf)


class Kernel:
    def __init__(self, module, abi):
        self.module, self.abi, self.name = module, abi, abi['entry']
        self.handle = C.c_void_p()
        _check(_api().luModuleGetFunction(C.byref(self.handle), module.handle, self.name.encode()))
        order = [(p['argument_index'], 'ptr', p) for p in abi['pointers']]
        if abi.get('scalar_buffer'):
            order += [(f['argument_index'], 'scalar', f) for f in abi['scalar_buffer']['fields']]
        self.args = [(kind, meta) for _, kind, meta in sorted(order)]
        self.last_gpu_ms = None

    def __getitem__(self, launch):
        if len(launch) not in (2, 3):
            raise ValueError('launch expects grid, block[, shared_bytes]')
        grid, block = _pad3(launch[0]), _pad3(launch[1])
        return lambda *args: self.launch(grid, block, *args, shared_bytes=launch[2] if len(launch) == 3 else 0)

    def enqueue(self, grid, block, *args, shared_bytes=0, stream=None):
        """Encode without waiting; pointer arguments must be persistent Buffer objects."""
        self.module._require_open()
        grid, block = _pad3(grid), _pad3(block)
        shared = operator.index(shared_bytes)
        if shared < 0:
            raise ValueError('shared_bytes must be nonnegative')
        dynamic = self.abi.get('dynamic_shared_alignment')
        if dynamic and shared == 0:
            raise ValueError('dynamic shared memory requires positive shared_bytes')
        if not dynamic and shared:
            raise ValueError('kernel has no dynamic shared memory')
        if shared > device().maxThreadgroupMemoryLength():
            raise ValueError('threadgroup memory exceeds device limit')
        if self.abi.get('required_simd_width') and (block[1:] != (1, 1) or block[0] % 32):
            raise ValueError('warp operations require 1D blocks divisible by 32')
        if len(args) != len(self.args):
            raise TypeError(f'{self.name} takes {len(self.args)} arguments, got {len(args)}')
        storage = []
        for (kind, meta), value in zip(self.args, args):
            if kind == 'ptr':
                if not isinstance(value, Buffer):
                    raise TypeError('enqueue pointer arguments must be Buffer objects')
                value._require_open()
                storage.append(C.c_uint64(value.ptr))
            else:
                fmt = _FMT[meta['type']]
                data = struct.pack('<' + fmt, *(tuple(value) if fmt == '4f' else (value,)))
                storage.append(C.create_string_buffer(data))
        params = (C.c_void_p * len(storage))(*(C.addressof(v) for v in storage))
        _check(_api().luLaunchKernel(self.handle, Dim3(*grid), Dim3(*block), shared, _stream(stream), params))

    def launch(self, grid, block, *args, shared_bytes=0, stream=None):
        """Synchronous NumPy-compatible launch; returns GPU boundary elapsed milliseconds."""
        if len(args) != len(self.args):
            raise TypeError(f'{self.name} takes {len(self.args)} arguments, got {len(args)}')
        buffers, writes, converted = [], [], []
        # Preserve identity aliases (the same array passed to multiple arguments).
        aliases = {}
        self.last_gpu_ms = None
        try:
            for (kind, meta), value in zip(self.args, args):
                if kind == 'scalar' or isinstance(value, Buffer):
                    converted.append(value)
                    continue
                arr = np.ascontiguousarray(value)
                want = _NP.get(meta['type'])
                if want is not None and arr.dtype != want:
                    raise TypeError(f"{self.name}.{meta['name']}: expected {np.dtype(want)}, got {arr.dtype}")
                if meta['access'] != 'read' and (not isinstance(value, np.ndarray) or not value.flags.writeable):
                    raise TypeError('output must be a writable numpy array')
                buf = aliases.get(id(value))
                if buf is None:
                    buf = Buffer.from_numpy(arr, stream)
                    aliases[id(value)] = buf
                    buffers.append(buf)
                converted.append(buf)
                if meta['access'] != 'read':
                    writes.append((buf, value))
            with Event() as start, Event() as end:
                start.record(stream)
                self.enqueue(grid, block, *converted, shared_bytes=shared_bytes, stream=stream)
                end.record(stream)
                synchronize(stream)
                for buf, value in writes:
                    buf.copy_to(value, stream)
                # Keep valid numerical results even when GPU profiling is unavailable.
                try:
                    self.last_gpu_ms = start.elapsed_time(end)
                except LudaError as exc:
                    if exc.code != PROFILING_DISABLED:
                        raise
            return self.last_gpu_ms
        finally:
            for buf in buffers:
                buf.close()


class Module(_Resource):
    def __init__(self, msl, abi):
        self.handle = C.c_void_p()
        self._closed = True
        self.msl, self.abi = msl, abi
        _check(_api().luModuleLoadData(C.byref(self.handle), msl.encode(), json.dumps(abi).encode()))
        self._closed = False
        # Lazily cache kernels; they retain the module for function lifetime.
        self.kernels = {}

    def __getitem__(self, name):
        self._require_open()
        if name not in self.kernels:
            meta = next((k for k in self.abi['kernels'] if k['entry'] == name), None)
            if meta is None:
                raise KeyError(name)
            self.kernels[name] = Kernel(self, meta)
        return self.kernels[name]

    def close(self):
        if not self._closed:
            _check(_api().luModuleUnload(self.handle))
            self._closed = True
            self.kernels.clear()


def load_cu(path):
    from .ludacc import compile_file
    msl, abi = compile_file(Path(path))
    return Module(msl, json.loads(abi))
