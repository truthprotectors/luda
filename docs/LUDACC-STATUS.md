# ludacc v0 — tasks 1–4

Implemented in `luda/ludacc/`, following `rd/answers/r2-codex.md` and the ABI decision in `docs/BUILD-PLAN.md`. The compiler uses pinned libclang 18.1.1 and AST-selected source edits to emit deterministic MSL and JSON ABI manifests. `luda/metal_rt.py` compiles and launches the resulting MSL through PyObjC on macOS. `luda/train.py`, `luda/dist.py`, and `luda/gguf.py` were not modified.

## Existing functionality

- `python -m luda.ludacc input.cu --emit-msl out.metal --emit-abi out.abi.json`.
- CUDA parsing without an NVIDIA SDK, using bundled declaration headers. The host parsing pass permits native `_Float16`; Metal ABI layout is explicitly defined, never inherited from the host ABI.
- Kernel pointer bindings in CUDA argument order; packed scalar buffers with explicit sizes, offsets, and alignments; mutable private scalar argument copies; used indexing builtins with Metal attributes. Up to 30 pointer bindings and a 4096-byte scalar packet.
- Static shared arrays, math functions, half and float4, source-located diagnostics, deterministic artifacts, and preservation of existing outputs on compile errors.
- The original five kernel snapshots remain unchanged. The user reports that those five kernels passed numpy-checked execution on a real M3 Ultra before this change.

## Task 3: shared memory and helpers

- `extern __shared__ T a[]` becomes a `threadgroup T*` argument at `[[threadgroup(0)]]`. One dynamic declaration is permitted per kernel call graph, including declarations in helpers.
- The ABI records `dynamic_shared_alignment: 16` and `dynamic_shared: {"buffer": 0, "size": "launch", "alignment": 16}`. Kernels without dynamic memory retain `dynamic_shared_alignment: null` and omit the additional object.
- `__device__` helpers receive inferred `device` or `threadgroup` pointer parameters, with const pointees preserved. Inference follows nested calls and shared array arguments. Conflicting spaces at call sites within one kernel graph, unknown provenance, and private pointers fail compilation. Helpers are emitted with kernel-specific names and forward declarations; each kernel graph is analyzed independently.
- Shared arrays declared in helpers are hoisted into the kernel and passed through helpers as threadgroup pointers. Nested kernel shared declarations are also hoisted. Dynamic declarations are removed from bodies and passed from the dynamic binding. Used indexing builtins propagate through the helper graph.
- `__syncthreads()` emits a threadgroup barrier with threadgroup and device memory flags. Conservative fixed-point taint analysis follows threadIdx-dependent locals, assignments, control-dependent assignments (including short circuit expressions), and helper arguments. It rejects collectives in divergent branches/loops and calls to collective-containing helpers from divergent control flow.
- Memory reads and helper return values are conservatively considered varying. Early returns before collectives, returns within collective loops, and break/continue in collective-containing functions are rejected. This can reject valid CUDA programs; it does not silently accept an unknown participation condition.

## Task 4: full-warp operations

Supported: `__shfl_sync`, `__shfl_xor_sync`, `__shfl_down_sync`, `__shfl_up_sync`, `__ballot_sync`, `__any_sync`, `__all_sync`, `__syncwarp` (including its default mask), and `warpSize` as the constant 32.

- Masks must be compile-time full masks (`0xffffffff`, including equivalent supported integral constant expressions). Partial and runtime masks fail compilation.
- Shuffle widths must be compile-time values in `{1, 2, 4, 8, 16, 32}`; omitted width is 32. Payloads are 32-bit signed/unsigned integers or floats.
- Indexed shuffle wraps the source within the caller's width subgroup. Up/down return the original value at subgroup boundaries. XOR allows reads from earlier subgroups and returns the original value for disallowed higher subgroup sources, following [CUDA's width rules](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html). All lanes execute the underlying Metal shuffle before the fallback selection; invalid sources are clamped to the caller's lane.
- Votes lower to Metal SIMD votes, with CUDA uint/int return types. Syncwarp emits a SIMD-group barrier with threadgroup and device memory flags.
- Collective participation analysis applies to warp operations and propagates through helpers. Warp-using kernels record `required_simd_width: 32`, including when only a helper contains the operation.
- Runtime pipeline creation checks `threadExecutionWidth`. Launches require one-dimensional blocks divisible by 32 and within the pipeline thread limit. No tail-lane or partial-warp emulation is provided.

## Runtime launch interface

```python
k[grid, block](...)                 # existing launch, zero dynamic bytes
k[grid, block, shared_bytes](...)   # CUDA's third launch argument
k.launch(grid, block, ..., shared_bytes=shared_bytes)
```

Dynamic launches call `setThreadgroupMemoryLength_atIndex_(round_up(shared_bytes, 16), 0)`. The runtime rejects negative sizes, missing/zero allocation for dynamic kernels, nonzero allocation for kernels without a dynamic binding, invalid dimensions, invalid warp blocks, and static-plus-rounded-dynamic memory exceeding the device limit. Buffer references remain alive through command completion.

The compiler does not infer a minimum allocation from arbitrary indexing expressions. Callers must supply enough shared bytes for their kernel's accesses; a positive allocation below the actual access requirement is not detected. Likewise, static array bounds, buffer lengths, aliasing, and general race freedom remain caller responsibilities. Implicit warp-synchronous shared-memory algorithms require explicit synchronization; this compiler is not a shared-memory race detector.

## Tests and execution

New fixtures and MSL/ABI snapshots:

- `dynamic_shared`: dynamic block reduction and launch-time allocation.
- `helper_shared`: nested device/threadgroup pointer inference and helper-local static shared reduction.
- `helper_dynamic`: helper-local dynamic shared allocation, pointer propagation, and block reversal.
- `warp_reduce`: helper-contained float shuffle reduction and warpSize.
- `warp_votes`: ballot, any/all, explicit/default syncwarp; GPU checks include ballot population counts.
- `warp_widths`: all four shuffle forms, all six widths. The GPU test checks every lane across multiple warps/blocks for every selector 0–33, negative indexed source, and large deltas/masks.
- `warp_exchange`: shared-memory reversal within each warp using syncwarp.

Linux rejection tests cover divergent direct/transitive barriers and warp collectives, tainted helper parameters, short circuit control, early exits, partial/runtime masks, invalid/runtime widths, ambiguous pointer spaces, multiple dynamic declarations, and the previous unsupported-feature cases. Recording-encoder tests check dynamic-memory rounding/binding, total memory limits, dimensions, pipeline width and block shape without importing Metal.

Run from the repository root:

```sh
.venv-ludacc/bin/python -m pytest tests/ludacc tests/test_metal_rt.py -q \
  --basetemp=/tmp/ludacc-test
# macOS, after installing pyobjc-framework-Metal and compiler dependencies:
python -m pytest tests/test_metal_rt.py -q
```

Full repository regression result: **109 passed, 14 skipped** (`.venv-ludacc/bin/python -m pytest tests -q --basetemp=/tmp/ludacc-all`). The existing environment needed the declared numpy and mlx-lm dependencies installed before this run; no production modules outside the compiler and Metal runtime were edited.

Latest targeted Linux result: **96 passed, 13 skipped**. All 13 skipped cases are GPU tests requiring macOS. No Metal compilation or execution of the new features was possible on this Linux host; Claude's M3 Ultra run remains required before claiming GPU acceptance.

## Remaining boundaries

Atomics, additional types/intrinsics, host launch rewriting, metallib generation, caching, and training-oriented kernel acceptance remain later design tasks. Templates, user macros/headers/types, local pointer variables, default helper arguments, pointer-returning helpers, recursion, indirect calls and arbitrary CUDA/C++ remain unsupported. Scalar constant evaluation supports a limited integral-expression subset and const references. Uniformity analysis deliberately favors rejection over attempting general control-flow proofs. Packaging of bundled headers and MLX integration were not changed.

## Mac GPU verification (Claude, 2026-12-07, Mac 3 M3 Ultra)
- Tasks 3-4 first run on the GPU: 4 warp tests failed to compile: `simd_vote` has no `get_mask()` in MSL.
  Fixed in `analysis.py` (+ 4 snapshots) to `uint(static_cast<simd_vote::vote_t>(simd_ballot(bool(p))))`.
- After the fix: **123 passed on Mac 3** (all ludacc snapshot/rejection tests + every GPU test against numpy:
  shuffle reduction, all shuffle lanes/widths/boundaries, votes/ballot count, __syncwarp shared exchange,
  dynamic shared memory, shared-memory helpers, plus the 5 earlier kernels).
