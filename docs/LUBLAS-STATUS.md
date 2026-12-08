# LUBLAS v0 handoff

Implemented under `luda/lublas/`. The original kernels passed Mac verification below;
the performance-round replacement awaits Metal compilation, numerical tests, and timing.
No changes to train.py, gguf.py, dist.py, lccl, libluda, or ludacc. The only existing
source edit is `luda/lora.py::_dims`, recognizing QuantLinearK's logical dimensions.
Automatic model conversion / GGUF loader integration is outside this change.

## Interface

```python
import mlx.core as mx
from luda.lublas import quantize, dequantize, matmul, transpose_matmul, QuantLinearK
from luda.lora import LoRALinear

# weights_np: float32 [N,K], K divisible by 256
raw = mx.array(quantize(weights_np, 'Q4_K'))  # or 'Q6_K'
layer = QuantLinearK(raw, 'Q4_K')
y = layer(x)                               # x[...,K] -> y[...,N]
adapter = LoRALinear(layer, r=16)
y32 = matmul(x.reshape(-1, x.shape[-1]), raw, 'Q4_K', output_dtype=mx.float32)
dx = transpose_matmul(dy, raw, 'Q4_K')
```

Raw bytes must have shape `[N, K/256 * block_bytes]`, dtype uint8. Q4_K uses
144-byte blocks; Q6_K uses 210-byte blocks. Little-endian fp16 scales are decoded
with byte reads, avoiding alignment assumptions. No bias is included. Quantizers
are simple NumPy fixtures producing valid GGUF layouts, not replicas of llama.cpp's
optimized scale-fitting quantizers. NumPy dequantization imports without MLX.

Forward and dX share chunk decoders with compile-time orientation. M <= 8
uses four SIMD groups per threadgroup, each reducing four output columns and
sharing activation loads. Forward GEMV lanes fetch all four rows' super-block coefficients in parallel,
then decode four consecutive weights per packed word. Transposed GEMV lanes
reduce packed rows and use the same four-weight decoder for adjacent columns.

Larger M uses 64x64 output tiles and 32-wide reduction tiles. Four SIMD groups
each accumulate a 4x4 array of 8x8 float fragments, using Steel's lane-to-fragment
mapping and `simdgroup_multiply_accumulate`. Activations retain their input dtype
in shared memory; decoded weights are staged as half. This adds half rounding of
weights in GEMM (including float32-output GEMM); the existing 1e-3 numerical
criterion must still pass. GEMV retains float32 decoded weights. Weight values
outside half's representable range are not covered by this fast-path validation.

Two padded threadgroup buffers stage the next tile before the current MMA,
with one barrier per iteration to publish the next tile and protect buffer reuse.
This is software pipelining, not an asynchronous copy API. Packed rows remain
contiguous in staging for both orientations; dX decodes along output N and loads
fragments without a device transpose. Each SIMD group reads sixteen chunks' coefficients in parallel and distributes
them to groups of eight lanes, each decoding four weights per packed load. Shared memory peaks at 20 KiB for
half/bfloat activations and 30 KiB for float32; outputs store directly from
fragment registers. Ragged M/N/reduction tails are zero-filled and stores masked.
No dense device weight allocation is produced. MLX's input contiguity handling
supports sliced inputs.

Outputs default to activation dtype. For the 1e-3 numerical check use
`output_dtype=mx.float32`: bf16 output rounding alone can exceed that threshold.
QuantLinearK captures a stopped weight in its custom function and exposes only
the activation as a differentiable argument; its VJP calls the transposed kernel.
It freezes its packed weight on construction. The closure is recreated per call
to avoid retaining stale weights after module weight loading; kernel objects are
cached. Higher-order derivatives, JVP, and vmap rules are not implemented.

## Validation and commands

Linux command (local environment needed gguf installed):

```sh
.venv-ludacc/bin/python -m pytest tests/test_lublas.py -q
```

Latest Linux result: **16 passed, 244 Metal tests skipped** (performance round 2).

Host tests cover random packed blocks with arbitrary scale/min bit fields,
signed Q6 scales, finite fp16 bit patterns including zero/subnormals/extremes,
bitwise float32 equality to gguf-py 0.19.0, quantization quality, constant inputs,
leading dimensions, and invalid inputs. Python compilation is also checked.

Mac handoff, from repo root with MLX and gguf installed:

```sh
python -m pytest tests/test_lublas.py -q
python -m luda.lublas.bench --dtype float16 --repeats 10
python -m luda.lublas.bench --dtype bfloat16 --repeats 10
python -m luda.lublas.bench --dtype float32 --repeats 10
```

The full Metal product grid tests both formats, both orientations, all three
activation dtypes, M={1,3,17,128,1000}, K={256,4096,11008}, N={64,4096}.
Comparison is relative Frobenius error <1e-3 against float32 dequantized matmul,
not elementwise relative error at near-zero outputs. Additional tests cover
M=8/9 dispatch boundary, N=19 tails, sliced inputs, default output dtype,
empty M, VJP dense-reference and directional finite differences for M=3/17,
batched module shape, frozen parameters, and toy LoRA regression loss reduction.
The largest cases allocate substantial dense references; run tests serially.

Benchmark reports median synchronized wall time and effective 2MNK/time TFLOPS
for each M={1,8,16,512,1024,2048}, K=N=4096. CPU quantization and warmup are excluded.
It measures direct forward/backward, GGUF MLX-array-op dequantization plus matmul,
MLX affine 4-bit quantized_matmul, affine mx.dequantize plus matmul, and cached
dense GEMM. Affine and cached dense backward baselines are also reported. MLX mx.dequantize does not decode GGUF K-block layouts, hence the
explicit GGUF decoder baseline. Affine weights are separately requantized from
the same dequantized GGUF weights; these are throughput comparisons, not identical
weight representations. Materializing baselines decode on each timed invocation;
cached dense GEMM excludes decoding and dtype conversion. Decode paths are checked
against NumPy before timing. Timing includes Python dispatch/synchronization.

## Pending Mac verification and uncertainties

- The replacement Metal sources have not been compiled or executed here. Run
  the full suite for all dtypes, VJP finite differences, and LoRA before timing.
  Explicit output template `T` and Claude's custom-function primal fix are retained.
- Local MLX Steel `gemm/mma.h` provided the `BaseMMAFrag<float,8,8>` coordinate
  mapping, `thread_elements()` loads, and float MMA idiom; `gemm/gemm.h` provided
  the padded shared-memory layout reference. No private Steel headers are needed
  at runtime. Mac compiler register allocation and occupancy remain unmeasured.
- New tests cover M=1/8/9/63/64/65, N=15/17/63/65/127/129, both formats and
  orientations, three activation dtypes, and three super-blocks per packed row.
  They exercise fragment edges, scale changes, reduction tails, and buffer reuse.
- No split-K or fused LoRA forward is implemented. The >=15 TFLOPS target,
  GEMV affine parity, >=4x speedup criterion, and full 7–8B training criterion
  are **not established** by Linux tests or the older Mac measurements.
- Run in a quiet GPU window and record GPU, dtype, MLX/macOS versions, and
  background load. Shared serving makes the historical figures incomparable
  to quiet runs. No serving processes are changed by this benchmark.

API conventions were checked against the upstream [MLX custom Metal kernel guide](https://github.com/ml-explore/mlx/blob/main/docs/src/dev/custom_metal_kernels.rst).
Codec results are cross-checked using [gguf-py](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/quants.py).

## Mac verification (Claude, 2026-12-07, Mac 4 M3 Ultra, GPU shared with TC serving)
Fixes found on the Mac: (1) bf16 output store needed an explicit cast -> output type is now template `T`;
(2) `mx.custom_function` passes a one-argument primal as the array itself, not a 1-tuple -> vjp fixed.
After the fixes the **full suite passes on Mac 4: 368 passed, 25 skipped** (all LUBLAS kernel-vs-dequant checks,
finite-difference gradchecks, LoRA-on-QuantLinearK training).
Speed, K=N=4096 (ms / TFLOPS):
| M | direct Q4_K fwd | GGUF dequant+matmul | MLX affine quantized_matmul | dense bf16 cached |
|---|---|---|---|---|
| 1 | 0.48 / 0.07 | 7.75 / 0.004 | 0.25 / 0.13 | 0.26 / 0.13 |
| 512 | 5.23 / 3.3 | 8.56 / 2.0 | 1.06 / 16.2 | 1.15 / 14.9 |
| 2048 | 19.5 / 3.5 | 10.6 / 6.5 | 3.22 / 21.3 | 3.23 / 21.2 |
Verdict: correct, and 16x faster than dequantize-every-call at M=1, but **5-6x slower than MLX's own quantized
matmul at training sizes** (the original tiled path used only one 8x8 MMA fragment per SIMD group). Q6_K is the same shape.
Until the perf round lands, `luda train` should convert GGUF K-quants once at load (to MLX affine or cached bf16).


## Performance round: expected on Mac (targets, not measurements)

K=N=4096, both Q4_K and Q6_K. These are acceptance targets for Claude's Mac
run, **not predicted or observed results**. Run the three dtype benchmark commands
above after the full test suite. Compare direct forward and backward separately
against the corresponding affine baseline from the same run. M<=8 should match
or beat affine; at M=1 the historical forward reference is about 0.25 ms / 0.13
TFLOPS, but the current same-run baseline is authoritative.

| Format | M | Direct forward expected on Mac | Direct transposed expected on Mac |
|---|---:|---|---|
| Q4_K | 1 | >= same-run affine TFLOPS | >= same-run affine backward TFLOPS |
| Q6_K | 1 | >= same-run affine TFLOPS | >= same-run affine backward TFLOPS |
| Q4_K | 8 | >= same-run affine TFLOPS | >= same-run affine backward TFLOPS |
| Q6_K | 8 | >= same-run affine TFLOPS | >= same-run affine backward TFLOPS |
| Q4_K | 512 | >=15 TFLOPS / <=1.1453 ms | >=15 TFLOPS / <=1.1453 ms |
| Q6_K | 512 | >=15 TFLOPS / <=1.1453 ms | >=15 TFLOPS / <=1.1453 ms |
| Q4_K | 1024 | >=15 TFLOPS / <=2.2906 ms | >=15 TFLOPS / <=2.2906 ms |
| Q6_K | 1024 | >=15 TFLOPS / <=2.2906 ms | >=15 TFLOPS / <=2.2906 ms |
| Q4_K | 2048 | >=15 TFLOPS / <=4.5813 ms | >=15 TFLOPS / <=4.5813 ms |
| Q6_K | 2048 | >=15 TFLOPS / <=4.5813 ms | >=15 TFLOPS / <=4.5813 ms |

If targets miss, retain the measured rows with dtype and direction. The first
profiling questions are register spilling from the 16 accumulators per SIMD,
occupancy at 20/30 KiB shared memory, transposed packed-read bandwidth, and
GEMV launch overhead. Do not replace the historical Mac table with target values.

## Perf round 1 measured on Mac 4 (Claude, 2026-12-07)
- As delivered: correct (246/246) but **0.46 TFLOPS** at M=2048 (8x slower than v0). Ablation on the Mac:
  MMA-only 0.46, MMA without fragment loads 1.35, fragment loads only 10.3 -> together they spilled.
- Root cause: `#pragma unroll` does not fully unroll in Metal; acc[4][4]/aa[4]/bb[4] fragment arrays were dynamically
  indexed and spilled. Fix (applied, all 11 sites): `_Pragma("clang loop unroll(full)")` as MLX steel does.
- After the fix (M=2048, K=N=4096, Q4_K, fp16 x): **6.1 TFLOPS** (11.25 ms) vs v0 3.5, GGUF dequant+matmul 6.5,
  MLX affine 21.3. fp32 x: 3.2 TFLOPS. Same kernel with tile restaging disabled (MMA + fragments only): **22.1 TFLOPS**
  -> the MMA core matches MLX; **~8 of 11 ms is staging** (lb_stage: per row per 32-wide tile, lane 0 alone computes
  lb_coeff then 2 simd_broadcasts; A tile copy; no real overlap of staging with MMA inside one simdgroup).


## Perf round 2: staging changes (Linux, 2026-12-07; Mac measurements pending)

The production `TILED` source, including the 4x4 accumulators, fragment loads,
MMA loop, BK=32, double buffering, barriers, and full-unroll pragmas, is unchanged.
Only staging and the GEMV decoder/metadata path changed:

- Each SIMD group owns sixteen 32-weight chunks. Lanes 0..15 compute one
  coefficient pair each in parallel, then `simd_shuffle` distributes each pair
  to eight lanes. Each lane decodes four adjacent weights. There is no serial
  lane-zero coefficient calculation and no new threadgroup barrier.
- Q4 reads four packed bytes into one word, extracting the correct low or high
  nibble of each byte. Q6 reads one low word and one high word, reconstructs
  four signed values, and selects the correct signed scale at the 16-value
  boundary. Byte-aligned packed vectors support Q6's 210-byte block stride.
  The packed-vector sizes and alignments follow Apple's
  [Metal specification, table 2.4](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=34).
- A copies four values per iteration. Packed float4/ushort4 reads preserve
  float32/half/bfloat bits and support unaligned dX rows; tail elements are
  individually masked. B stores half4. GEMV uses vector activation reads for
  half/float and scalar conversion for MLX's software bfloat type.
- Forward GEMV fetches all 32 `(column, chunk)` coefficient pairs for four
  super-blocks in parallel, then decodes four weights per lane. Transposed
  GEMV already computed metadata per lane; it now uses the wider decoder too.

BK=64 was considered but deferred: with unchanged double buffering and padded
layouts it needs 36 KiB even for half A/B (54 KiB for float A), beyond a 32 KiB
threadgroup budget. Retaining BK=32 also preserves the measured working MMA loop.
Float32 inputs retain their precision rather than being implicitly cast to half:
existing finite-difference tests exercise the fp32 primal. Vectorized copies
address that path without introducing another rounding discontinuity. Half-input
ablation runs remain the primary performance acceptance case; no fp32 speedup
or tolerance result is claimed before Mac validation.

`python -m luda.lublas.ablate` reports CSV timings for both formats, forward/dX,
and M=512/1024/2048 at K=N=4096. It prints device, OS, MLX version, dtype, median
synchronized wall milliseconds, and work-equivalent TFLOPS. All inputs are
materialized before timing; compilation/warmup are excluded.

- `full`: invokes the production dispatch with float32 output.
- `mma-only`: initializes both ping-pong slots with the first reduction tile,
  disables restaging, and retains the exact fragment/MMA loop and barriers.
  The initial copies are included. Its output deliberately repeats that tile.
- `staging-only`: retains copies, buffer order, and barriers; replaces the MMA
  with a checksum consuming every staged value, written to a separate float32
  output. This prevents dead-store elimination but adds checksum/read overhead.
  Its TFLOPS is work-equivalent, not executed floating-point throughput.

These times are diagnostic, **not additive**. New Mac tests check the vector
GGUF decoder against NumPy on arbitrary metadata/packed fields, including
unaligned Q6 blocks; both ablation outputs are checked against independent
references for both orientations and all three activation dtypes. Existing
numerical, VJP, LoRA, dispatch-boundary, and ragged-tile tests are retained.

Local validation: **16 passed, 244 skipped**; Python compilation and ablation
CLI help pass. This Linux environment has no Metal runtime, so kernel compilation,
Mac correctness, GEMV parity, and the **>=15 TFLOPS forward/dX target remain
unverified**. Run on Mac 4 in a quiet GPU window:

```sh
python -m pytest tests/test_lublas.py -q
python -m luda.lublas.ablate --dtype float16 --repeats 10
python -m luda.lublas.ablate --dtype bfloat16 --repeats 10
python -m luda.lublas.ablate --dtype float32 --repeats 10
python -m luda.lublas.bench --dtype float16 --repeats 10
```

Record measured full/MMA/staging rows here before claiming the target. The
historical round-1 measurements above remain unchanged.

## Perf round 2 measured on Mac 4 + integration (Claude, 2026-12-07; GPU shared with TC serving)
- Staging rewrite (Codex) passes 260/260 on the Mac. K=N=4096, fp16 x, TFLOPS (MLX affine quantized_matmul in brackets):
  M=2048 Q4_K fwd 16.1 / dX 16.0, Q6_K 16.0 / 15.0 [21.3] | M=1024 14.4 / 13.8 | M=512 11.8 / 11.8 [16.2] |
  M=1 0.355 ms [0.224 ms]. Target (>=15 at M>=512) met at M>=2048 only.
- `luda.gguf.load_gguf(kquant="direct")` (default) keeps every Q4_K/Q6_K block projection as raw blocks in
  QuantLinearK; `apply_lora` wraps QuantLinearK; `luda train` logs the count.
- **MLX 0.32.5 bug found**: `mx.load` decodes GGUF **Q4_K** wrongly (blk.0.attn_k: max |mlx - gguf-py| 0.734 vs weight
  scale 0.811); its Q6_K decode is right (1e-4). With MLX's decode TC-Mini-1.7B-Q4_K_M answers garbage; with LUDA's
  direct kernels it answers "Paris". Fix: every Q4_K tensor not kept raw is re-decoded with gguf-py (`_fix_mlx_q4k`).
  After that direct vs dequant logits agree to 4e-4 (scale 35).
- **First QLoRA on a K-quant GGUF**: TC-Mini-1.7B-Q4_K_M (made with llama-quantize on Mac 3), 196 K-quant layers on
  LUBLAS, LoRA r16 all 28 layers, batch 32: val loss 3.61 -> 0.0047 in 60 steps, 488 loss-tok/s, peak 14.5 GB.

## Perf round 3: occupancy, GEMV, and compiled LoRA (Linux, 2026-12-07)

Implementation complete; Mac correctness and timing are pending. The measured
round-2 numbers above remain the baseline, not measurements of this revision.

- `dispatch.choose_tile(M, C)` owns the measurement-free policy, shared by
  production and ablation. C is N for forward and K for dX. M<=8 selects GEMV;
  otherwise fewer than 1024 baseline groups (`ceil(M/64)*ceil(C/64)`) selects
  32x64, and larger grids retain 64x64. At M=512, C=4096 this gives 1024 groups
  instead of 512. The 32x64 variant retains four SIMD groups, BK=32, double
  buffering and full unrolling; each SIMD computes 16x32 with eight accumulators.
  A staging and shared storage shrink with the tile; B staging is unchanged.
  The 64x64 fragment/MMA body retains its previous ordering.
- Forward GEMV assigns four packed rows to each SIMD group. Each lane handles
  eight weights per super-block from one byte-aligned low uint load (plus one
  high uint for Q6), holds two activation float4s in registers and reuses them
  across all four rows. Metadata is decoded once per 32-weight chunk per row
  and shuffled; accumulation and `simd_sum` remain float32. **Layout detail:**
  GGUF Q4_K does not pack eight consecutive logical weights in one uint: its
  two four-weight runs are 32 apart (64 for the Q6 low nibbles). This path uses
  both halves without repacking the model or loading the low word twice.
  The transposed GEMV keeps its independent-row reduction and decode4 path.
- `QuantLinearK.forward` is explicit and `__call__` delegates to it. Shape/type
  validation and dispatch are static during tracing; no array values are read
  by Python. The activation-only VJP and live per-call weight capture remain.
  Existing `LoRALinear` composes the adapter matmuls; no fused epilogue or new
  `matmul(lora=...)` API is needed. Neither `luda/gguf.py` nor `luda/lora.py`
  was edited. New Mac tests compare eager/compiled base and LoRA forwards,
  adapter gradients, input VJP, and an adapter change after tracing, including
  the state-capturing micro-step pattern used by `luda train --compile`.
- Ablation defaults to M={1,8,64,256,512,1024,2048}, both directions/formats,
  and prints a `tile` CSV column. M<=8 reports production GEMV only: MMA-only
  and staging-only are not meaningful for that kernel. Larger cases ablate
  the same tile selected by production. Both tile sizes have diagnostic-output
  tests; additional 31/32/33-row tails and arbitrary-field GEMV checks cover
  addressing and scale boundaries.

Local validation: `python -m pytest tests/test_lublas.py -q`: **25 passed,
280 skipped** (Metal unavailable). Python compilation and ablation CLI help
pass. The compiled-training tests are among the skipped Mac tests; this does
not establish Mac compiler acceptance, compiled training parity, GEMV affine
parity, or >=15 TFLOPS at M=512. Run on the Mac:

```sh
python -m pytest tests/test_lublas.py -q
python -m luda.lublas.ablate --dtype float16 --repeats 10
python -m luda.lublas.ablate --dtype bfloat16 --repeats 10
python -m luda.lublas.ablate --dtype float32 --repeats 10
python -m luda.lublas.bench --dtype float16 --repeats 10
```

## Round 3 measured on Mac 4 (Claude, 2026-12-07)
- 319/319 Mac tests (incl. compiled == eager). `luda train --compile` on TC-Mini-1.7B-Q4_K_M: identical loss to eager
  (0.6015 / 0.1342, val 0.0040), same speed (~485 loss-tok/s at batch 32).
- 32x64 tile: helps at M<=256 (Q4_K M=256 fwd 5.9, Q6_K 8.2 TFLOPS) but M=512 got 10.6 vs 11.8 with 64x64 -> Claude set the
  switch to < 512 groups (M=512 back to 11.7). GEMV (M=1) unchanged at 0.36 ms vs MLX affine 0.22 ms: open.
- Diminishing returns from blind tuning: next kernel work should be done with Mac access (Claude-driven ablations).
