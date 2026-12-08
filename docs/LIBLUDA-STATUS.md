# libluda v0: Mac validation handoff

Implemented Kimi tasks 1–7 in `libluda/luda.h`, `libluda/luda.mm`,
`libluda/build.sh`, and `luda/libluda.py`. The only existing module changed is
`luda/__init__.py`, which lazily exports the `libluda` module. Existing top-level
`luda.Stream` and `luda.Event` keep their existing backends; use
`luda.libluda.Stream` and `luda.libluda.Event` for this runtime.

**Objective-C++ has not been compiled and Metal has not been run here.** This
Linux environment cannot verify SDK declarations, ARC compilation, Metal
validation, numerical results, or GPU timings. Claude should run:

```sh
./libluda/build.sh
python3 -m pytest tests/test_libluda.py -v
MTL_DEBUG_LAYER=1 python3 -m pytest tests/test_libluda.py -v
```

The Python environment needs NumPy, pytest, and ludacc's existing clang/libclang
requirements. It does not need PyObjC. No offline Metal compiler is used. The
library builds next to `build.sh`; Python loads that path by default, or the path
in `LUDA_LIBRARY`. The integration tests deliberately skip unless the default
`libluda/libluda.dylib` exists on Darwin.

## Implemented contract

- Pure-C opaque handles, thread-local current context, device enumeration/name/
  supported attributes, error strings, deterministic invalid-handle checks.
  Public entry points serialize host bookkeeping with one mutex. Context creation
  makes that context current. Null `luCtxSetCurrent` clears it. Destroying a
  context drains its streams and invalidates its children. Small handle records
  remain as tombstones until process exit to prevent address reuse of handles.
- `luModuleLoadData(out, msl, abi_json)` accepts NUL-terminated UTF-8 MSL source
  and ludacc ABI JSON v1. It calls `newLibraryWithSource:options:error:`. Compiler
  and pipeline errors return native error codes and print NSError to stderr.
  `luModuleLoad(out, path)` loads a metallib with a JSON sidecar at
  `path + ".abi.json"`, falling back to replacing `.metallib` with `.abi.json`.
  Modules invalidate their functions on unload; encoded commands retain Metal
  resources through completion.
- Metadata is validated for JSON types, version, unique entries/ordinals,
  contiguous argument order, pointer binding order, scalar offsets/bounds/
  overlap, alignment, and supported dynamic-shared/SIMD requirements.
  `luFunctionGetArgInfo` returns a borrowed array valid until function/module/
  context destruction. Scalars include their packed-struct offsets.
- Shared-storage allocation uses the CPU `MTLBuffer.contents` address as the
  `LUdeviceptr`. Ordered address-range lookup resolves interior pointers to
  `(buffer, offset)`. Launch offsets must meet the emitted pointer alignment.
  Free accepts only allocation bases and drains all streams in that context.
  Copies and memset drain the selected stream and run synchronously on the host;
  overlapping copies use `memmove`. Callers must provide valid host addresses.
  `luMemGetInfo` is the recommended working-set budget minus this process's Metal
  allocation count, clamped at zero; it is not a device-wide free-memory query.
- `luLaunchKernel` consumes `void **params` in CUDA argument order. Every element
  points to either a `LUdeviceptr` value or scalar bytes. Pointer parameters bind
  at buffers `0..P-1`; scalar bytes pack into a zero-filled struct at buffer `P`.
  Scalar storage is copied while encoding. Grid dimensions count blocks. Block
  dimensions, pipeline thread limits, SIMD constraints, and static-plus-dynamic
  shared memory limits are checked. Dynamic shared memory rounds to 16 bytes
  and binds at threadgroup index 0. The packed scalar struct is limited to 4096
  bytes (Metal `setBytes` limit).
- Each stream, including default stream 0, has its own command queue. Up to 64
  dispatches share one compute encoder/command buffer. A conservative
  `MTLBarrierScopeBuffers` memory barrier follows each dispatch. Synchronize,
  query, and event boundaries flush partial batches; query does not wait.
  Completed command buffers are reaped, with GPU failures sticky on the stream.
  The debug counter counts committed command buffers in the current context,
  including event markers and wait command buffers. A plain 10,000-launch run
  uses exactly 157 command buffers.
- Default stream 0 is independent of explicit streams: there is no CUDA legacy
  default-stream implicit synchronization. Explicit event dependencies are
  required for data shared across streams. `luStreamAddCallback` synchronizes,
  then calls the callback once outside the lock, on the calling thread. This is
  a blocking v0 callback implementation.
- Events use `MTLSharedEvent`, with a fresh fence per recording. Already encoded
  waits retain their original recording even when the event is re-recorded on
  another stream. Record commits earlier work, then commits a tiny blit marker
  and GPU signal. Wait commits earlier work, then a GPU wait. Waiting on a never
  recorded event is a no-op; querying, synchronizing, or timing an unrecorded
  event returns `LU_ERROR_INVALID_VALUE`. Query on unfinished work returns
  `LU_ERROR_NOT_READY`. Destroyed events may still be retained by queued work.
- Elapsed time uses the difference between GPU end timestamps of boundary
  command buffers. These are in the same system mach-time domain, per
  [Apple's GPUEndTime documentation](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpuendtime?language=objc).
  Both events must be complete. Missing/zero/nonfinite timestamps return
  `LU_ERROR_PROFILING_DISABLED`; reversed endpoints return invalid value.
  This measures the interval between GPU boundaries, including intervening
  scheduling gaps and marker overhead. It is not isolated kernel execution
  time. There is no counter-sample fallback or fabricated CPU duration.

## Python usage

```python
from luda import libluda as rt

mod = rt.load_cu("tests/ludacc/kernels/saxpy.cu")
k = mod["saxpy"]
k[(n + 255) // 256, 256](x, 2.5, y, n)  # NumPy, synchronous copy-back
print(k.last_gpu_ms)
```

The NumPy call shape matches `metal_rt`, including a third launch item for
shared bytes, scalar packing, dtype checking, noncontiguous copy-back, and
`last_gpu_ms`. If profiling is unavailable the numerical result is copied back
and `last_gpu_ms`/the return value is `None`; direct `Event.elapsed_time` exposes
the native profiling error. Passing the same array object twice preserves its
identity alias. Separate overlapping NumPy views are staged independently, as
in the prototype; use `Buffer.view` for explicit aliasing.

For batching, upload once and pass persistent `Buffer` objects to `enqueue`:

```python
with rt.Buffer.from_numpy(x) as bx, rt.Buffer.from_numpy(y) as by, rt.Stream() as s:
    for _ in range(10000):
        k.enqueue((n + 255) // 256, 256, bx, 2.5, by, n, stream=s)
    s.synchronize()
    by.copy_to(y)
```

`Buffer`, `Module`, `Stream`, and `Event` have `close()` and context-manager
support. `Buffer.view(byte_offset, nbytes)` retains its parent; explicitly
closing the parent invalidates the view. `Event.record(stream)`,
`stream.wait_event(event)`, `event.synchronize()`, and
`start.elapsed_time(end)` provide explicit ordering/timing. Python lazily creates
one process-lifetime context and makes it current on each calling thread.

## Checks and remaining uncertainty

Linux checks performed:

- `build.sh`: C11 header syntax check with `-Wall -Wextra -Werror` passed.
- Python byte compilation passed; importing `luda.libluda` does not load a dylib.
- All 35 public header declarations have matching native definitions; ctypes
  struct sizes and scalar packing across all emitted ABI fixtures checked.
- `.venv-ludacc/bin/python -m pytest tests/ludacc/test_ludacc.py tests/test_libluda.py -q`:
  81 compiler tests passed; 24 Metal integration cases skipped as intended.
  The system Python lacks clang bindings, so compiler tests require the existing
  `.venv-ludacc` environment here.

The Mac suite imports all kernel/reference tests from `test_metal_rt.py` with
its own ctypes fixture, including their parametrization. Additional cases cover
10,000 launches/157 command buffers, offset allocation binding, overlap copies,
bounds rejection, memset, scalar snapshots across a batch, noncontiguous output,
two-stream event ping-pong and re-recording, 1,000 strictly increasing positive
GPU intervals, empty event boundaries, malformed ABI, callback reentrancy, stale
handles, context ownership, and oversized blocks. Timing-specific tests accept
only the explicit profiling-disabled error when timestamps are unavailable.

Specific Mac verification needed:

1. Clang/ARC acceptance of strong Metal objects in the C++ records/containers,
   Objective-C generic arrays, and SDK method/property spelling. The deployment
   target is macOS 11; there is no older-OS fallback.
2. Apple GPU validation of buffer barriers inside a serial compute encoder,
   pointer offsets meeting the emitted element alignment, mixed half/float4
   scalar layout, and 16-byte dynamic shared allocation. No extra alignment is
   silently imposed beyond ludacc metadata.
3. Actual availability and precision of GPU timestamps for the tiny blit marker.
   Monotonic positive timing and the 1,000-boundary loop have not run here.
4. Shared-event ordering and retained-resource lifetime after event re-record,
   module unload, and object destruction. The code relies on ordinary Metal
   command buffers retaining referenced resources (the default).
5. The metallib file loader and sidecar convention have not been exercised;
   this environment and the target Macs have no offline Metal compiler.
6. This v0 serializes host API calls and uses blocking host copies/callbacks.
   It has no throughput claim beyond the command-buffer-count test. Handle
   tombstones accumulate until process exit; allocation records do not. Metal
   allocation failures return out-of-memory; extreme C++ bookkeeping allocation
   exhaustion is not translated into a C error.

SM count, threads per SM, and an integer total-memory attribute return
`LU_ERROR_UNSUPPORTED` rather than guessed values or truncated byte counts.
Use `luDeviceGetName` for the name and `luMemGetInfo` for the size_t budget.
Graphs/capture, MLX interop, profiling tools, priorities, managed-memory aliases,
and the separate CUDA runtime convenience API are outside this v0 scope.

## Mac verification (Claude, 2026-12-07, Mac 3 M3 Ultra)
- `libluda/build.sh` compiled luda.mm with Apple clang 21 on the first try: no errors.
- First GPU run 22/24: luEventElapsedTime returned INVALID_VALUE for very short kernels because the blit
  markers finish out of order with compute (end-marker GPUEndTime < start-marker GPUEndTime). Fixed: interval is
  start-marker GPUStartTime -> end-marker GPUEndTime (always contains the work; +a few us). Now **24/24, 3 runs in a row**.
- Full suite on Mac 3: **182 passed, 1 skipped** (LCCL loopback-alias test skipped on macOS: lo0 has only 127.0.0.1).
