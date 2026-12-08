# LCCL v0 status

Implemented 2026-12-07: TC tasks 2, 3, 4, 6, 9 and minimal 11, with the requested CPU-only v0 scope. No Metal, GPU runtime, CMake, nanobind, or external C++ dependencies.

## What works

- `lccl/lccl.h`: blocking C ABI for communicator init/destroy, all-reduce, all-gather, reduce-scatter, broadcast, barrier, and error strings. F32/F16/BF16; SUM/AVG/MAX. Reduce-scatter takes **receive count**, with `nranks * recvcount` input elements. All-gather takes **send count**. Exact in-place buffers are supported; partial overlap is unsupported. All ranks must call matching collectives in the same order.
- `lccl/lccl.cpp`: rank-0 TCP rendezvous validates ranks/world/stream count, followed by direct peer connections. All-reduce distributes shard j to rank j, reduces locally, then distributes each reduced shard to every peer. Uneven partitions, empty shards and zero counts work. All-gather and reduce-scatter also work independently. Broadcast sends directly from root to all peers.
- Persistent workers stripe configurable `LCCL_CHUNK` byte chunks over `LCCL_STREAMS` sockets per peer (default 3). Independent blocking send/receive jobs avoid send/send deadlocks; `MSG_WAITALL` receives use the remaining collective deadline as their socket timeout. Each peer/stream has independent send and receive jobs. Receivers lock only the output chunk being reduced; socket I/O never holds that lock. F32 accumulates directly into the output shard; low precision retains FP32 accumulation. A reusable receive chunk per peer/stream is still required for socket input, but there is no subsequent staging memcpy. Socket setup requests TCP_NODELAY and 8 MiB send/receive buffers; OS limits can cap effective buffer sizes.
- CPU reductions throughout; F32 NEON vector reduction under `__ARM_NEON`, scalar fallback elsewhere. F16/BF16 decode into FP32 accumulators and round once on output (round-to-nearest, ties-to-even). AVG divides the FP32 accumulator before output conversion.
- `LCCL_TIMEOUT_S` (default 10, integer seconds) sets one deadline for communicator setup and one for each blocking collective. Disconnects, stalls and collective metadata mismatches return errors. Failure shuts down peer sockets; destroy the failed communicator instead of reusing it. Destroy is local and does not require a barrier.
- `luda/lccl.py`: ctypes binding passes contiguous native NumPy buffer pointers directly. F32 uses `np.float32`, F16 uses `np.float16`, BF16 uses `np.uint16` containing raw BF16 bits. MLX conversion evaluates the array before `np.asarray`; this may copy. BF16 uses a uint16 view for NumPy interoperability. Results are converted back to MLX when the input is MLX.
- `Comm.from_env()` reads `MLX_RANK`, `LUDA_LCCL_MESH`, `LUDA_LCCL_BOOTSTRAP`, and optionally `MLX_WORLD_SIZE` (or `WORLD_SIZE`). Without an explicit world size, it infers size from the mesh, or defaults to 1. `LUDA_LCCL_LIBRARY` can override the shared-library path.
- `luda.dist` changes are confined to `all_reduce`, `all_gather`, `broadcast_tree`, and `average_gradients`, enabled by `LUDA_COLLECTIVES=lccl`. The unset/default branches retain the existing MLX behavior. Gradient bucketing is retained. `min` is implemented as negated MAX. Existing group initialization/rank/world-size helpers still use MLX. Package-level MLX exports are loaded lazily so host-only LCCL tools can run on Linux.

## Build and local use

From the repository root:

```sh
./lccl/build.sh
python -m pytest tests/test_lccl.py -q
python -m luda.lccl_perf -i 5 -w 1
```

The build uses `c++ -O3 -shared -fPIC -std=c++17 -pthread`, producing `lccl/liblccl.so` on Linux or `lccl/liblccl.dylib` on macOS. `CXX` may select another compiler. Python tests need NumPy and pytest; host-only tools do not need MLX. The binding defaults to the library in the source checkout; wheel bundling is not implemented.

Four local ranks, no mesh file:

```sh
export LUDA_LCCL_BOOTSTRAP=127.0.0.1:5555
export MLX_WORLD_SIZE=4
for rank in 0 1 2 3; do
  MLX_RANK=$rank python -m luda.lccl_perf -e 16M -i 5 -w 1 &
done
wait
```

Reserve TCP ports `base` through `base + nranks`: rendezvous uses `base`, rank r's direct listener uses `base + 1 + r`. For the example above, these are 5555–5559. Without a mesh, direct peer addresses are all 127.0.0.1; bootstrap alone does not configure multi-host payload transport.

The default performance sweep is 8 bytes through 256 MiB, doubling sizes. It reports out-of-place and in-place time, algbw, busbw and verification; all ranks verify, rank 0 reports the slowest rank's mean time. `algbw = bytes / seconds / 1e9`; `busbw = algbw * 2*(nranks-1)/nranks`. Options include `--dtype f32|f16|bf16`, `--op sum|avg|max`, `-b`, `-e`, `-f`, `-i`, `-w`, and `--no-verify`. Verification defaults on. Buffer reset for in-place runs is outside timing; host conversion/reduction and collective call overhead are inside timing.

## Run on the four Macs

Use the same checkout on each Mac, with the TB5 aliases from `docs/BUILD-PLAN.md` already configured and reachable. Build locally on **each** Mac:

```sh
cd /Users/Shared/luda
./lccl/build.sh
```

Start the following concurrently on Mac1, Mac2, Mac3 and Mac4, setting `MLX_RANK` to **0, 1, 2 and 3**, respectively. Use the Python environment containing LUDA/NumPy on each host:

```sh
cd /Users/Shared/luda
export MLX_RANK=0                    # change per Mac
export MLX_WORLD_SIZE=4
export LUDA_LCCL_MESH=/Users/Shared/luda/hosts/fleet-tb5-mesh.json
export LUDA_LCCL_BOOTSTRAP=192.168.1.10:5555
export LCCL_STREAMS=3
export LCCL_TIMEOUT_S=30             # allows time to start all four terminals
python -m luda.lccl_perf -i 20 -w 5
```

`192.168.1.10` is rank 0's LAN address; substitute its reachable current management address if needed. Bootstrap uses that address only for rendezvous. Data uses the TB5 mesh: a rank-i outgoing socket binds `links[i][j]` and connects to `links[j][i]` on peer j. Listeners bind wildcard IPv4 addresses. Allow the corresponding TCP ports on each host. The mesh file is read independently on every rank, so use identical contents.

For existing distributed training launches, set `LUDA_COLLECTIVES=lccl`, `LUDA_LCCL_MESH` and `LUDA_LCCL_BOOTSTRAP` **on every launched rank**; retain the existing MLX launcher/group setup for rank/world-size helpers. No changes to `train.py`, `gguf.py`, `ludacc`, or `metal_rt` were made.

## Validation performed on Linux

`./lccl/build.sh` succeeded. The public header also passed a C11 syntax check; the implementation passed C++17 `-Wall -Wextra -Werror` syntax checking.

` .venv-ludacc/bin/python -m pytest tests/test_lccl.py -q `: **32 passed in 32.70 seconds**.

Coverage includes:

- Four fresh processes using multiprocessing `spawn` for each collective/dtype combination. F32/F16/BF16, SUM/AVG/MAX, counts 0, 1, 7 and 1,000,003; reduce-scatter uses these as receive counts. Every broadcast root and in-place all-reduce/broadcast are checked against NumPy.
- Stream counts 1/3/4, world sizes 1/2/3/4, and distinct reciprocal loopback mesh addresses.
- SIGKILL and SIGSTOP of one established peer: all three survivors return errors under a 2-second deadline, with 0.5-second scheduling allowance in the assertion. Missing-rank initialization also times out. Mismatched collective counts fail, and failed communicators reject reuse.
- FP32 accumulation probes for low-precision inputs, random values against a float64 oracle, and all 65,536 F16 bit patterns round-tripped through FP32.
- The actual `dist.average_gradients` bucket path compared with plain NumPy mean, including nested gradients, multiple buckets and mixed F32/F16 leaves. Linux substitutes only MLX array/tree plumbing; the distribution code and four-rank TCP operations are real. Opt-in all-reduce/all-gather/broadcast-tree paths are also exercised.
- A three-rank benchmark CLI sweep from 8 bytes through 1 MiB, verifying both buffer modes. Separately, the full default 8-byte–256-MiB sweep completed with verification in both modes at world size 1 (`-i 1 -w 0`). Loopback/single-rank results are not TB5 bandwidth measurements.

## Gaps and next validation

The original implementation was validated on the Macs as recorded below. The performance changes in this round have only been executed on Linux; macOS/arm64 validation of these changes, real MLX conversions (including BF16 views), and training loss curves remain outstanding. The Linux trainer-equivalence check is not a 50-step MLX trainer comparison.

This v0 uses CPU reduction, one bounded receive chunk per peer/stream, and ordinary TCP kernel buffering. It does not implement TC's GPU dispatch threshold, Metal shared-buffer path, MSG_ZEROCOPY, SPSC depth-8 receive ring, RDMA, asynchronous work/stream events, all-to-all/group fusion, ring/RHD fallback, raw-link budget probe, JSON benchmark reports, or hardware performance CI gates. Persistent workers use condition variables once per phase, not per chunk. FP32 accumulation order depends on receiver scheduling; results need not be bit-identical across runs or to MLX. Payload encoding assumes peers have the same native byte order.

Measure on the four Macs before asserting TC's latency or bus-bandwidth targets. Use the sweep to compare `LCCL_STREAMS=1`, `3`, and `4`, then validate real MLX gradients and training in a quiet-GPU window.

## Measured on the 4 Macs (Claude, 2026-12-07, TB5 mesh, Macs also serving TC models)
- LCCL builds natively on all 4 Macs (NEON). 4-rank all-reduce f32 **verifies OK at every size 1 MB-256 MB**.
- Speed: 4 ranks busbw ~2.9-3.0 GB/s (algbw ~2.0) from 8 MB up. 2 ranks over one link (Mac1-Mac2, 64 MB):
  algbw 2.49 GB/s with 1 stream, 3.40 GB/s with 3 streams. MLX ring on the same mesh: busbw 5.5 GB/s.
- Raw TCP hardware ceiling (python sockets, 8 MB buffers, 4 GB per link, from Mac 1):
  one link 6.37-6.55 GB/s; all three links at once 4.64-5.02 GB/s each = **13.9 GB/s aggregate per node**.
- So the links run concurrently (2.2x one link) and LCCL is software-limited at ~3 GB/s/node egress, 4.6x below
  the hardware. One-shot at 13.9 GB/s/node would give busbw ~9 GB/s on 4 Macs (1.7x the MLX ring).


## Linux performance round (2026-12-07)

The Mac target remains **unverified**: this machine cannot reach the Macs. These
measurements are a four-process loopback CPU/memory/transport proxy, not a prediction
of TB5 bus bandwidth. The C ABI, Python binding and `dist.py` behavior are unchanged.
All hosts must rebuild together: rendezvous now checks chunk size as well as stream
count, with a new wire magic to reject incompatible transports.

Changes retained:

- Independent blocking send/receive jobs on full-duplex peer sockets, with
  `MSG_WAITALL` and syscall timeouts refreshed against the collective deadline.
  Setup stays nonblocking. Polling happens only when nonblocking I/O cannot progress.
- A persistent worker pool (18 workers/rank at four ranks and three streams),
  replacing thread creation for every header/scatter/gather phase. Condition
  variables operate at phase boundaries, not per payload chunk.
- F32 SUM/AVG uses a compiler-vectorizable float loop and accumulates directly in
  the output shard. All-reduce no longer allocates/copies a separate shard or FP32
  accumulator. Exact in-place reduce-scatter retains temporary accumulation where
  its output overlaps an outgoing shard. F16/BF16 still accumulate in FP32.
- Reused bounded receive buffers per peer/stream; one mutex per output chunk,
  held only for reduction. Receiving and sending remain independent. A socket cannot
  add bytes directly into existing floats, so a receive buffer remains necessary;
  its contents are reduced directly without an intermediate staging copy.
- `LCCL_CHUNK` is an integer **byte count**, a positive multiple of four up to
  64 MiB, identical on all ranks. Default remains **524288** after testing 2 and
  8 MiB. `LCCL_STREAMS` remains 3. Socket buffers still request 8 MiB.

`python -m luda.lccl_perf --raw-tcp` now measures two socket-only all-to-all
phases with the same shard sizes, stream striping, chunk size and traffic volume
as scatter/gather. Separate sender/receiver jobs use reusable buffers and a
persistent Python thread pool. Payload bytes are verified outside timing.
LCCL supplies rendezvous, barriers and maximum-rank timing summaries **outside**
the measured region; timed work performs only socket payload transfer and thread
pool dispatch. No reduction or full-buffer memcpy is timed. The existing
`algbw`/`busbw` columns use the same all-reduce normalization; `raw` is a payload
ceiling proxy, including Python dispatch overhead, not a NIC line-rate claim.
Use default f32/sum options with raw mode. Raw uses additional ephemeral listener
ports, including when a mesh is supplied.

Host: Linux x86-64, dual Xeon E5-2695 v4, 72 logical CPUs. Four ranks share this
host's memory and loopback stack; no affinity pinning. `OPENBLAS_NUM_THREADS=1`,
`LCCL_TIMEOUT_S=60`, three streams unless specified. Linux `wmem_max` and
`rmem_max` are **212992 bytes**, so the requested 8 MiB socket buffers are capped.
This is materially different from the Macs. Measurements vary with scheduling
and NUMA placement; the tables are measured runs, not statistically isolated
attributions of each optimization's effect.

Exploratory measurements at 256 MiB, `-i 5 -w 2` (GB/s busbw):

| Cumulative variant | chunk | out | in |
| --- | ---: | ---: | ---: |
| Original | 512 KiB | 1.327 | 1.247 |
| Direct F32 accumulation/vectorizable sum; poll only on no progress | 2 MiB | 2.296 | 2.180 |
| Independent senders; one lock-free reducer per stream | 2 MiB | 2.178 | 2.028 |
| Blocking directional I/O + MSG_WAITALL | 2 MiB | 2.276 | 2.574 |
| Persistent pool, serial peer receives | 512 KiB | 2.064 | 2.190 |
| Persistent pool, serial peer receives | 2 MiB | 1.251 | 1.157 |
| Persistent pool, serial peer receives | 8 MiB | 1.259 | 1.168 |
| Persistent pool, independent peer receives | 512 KiB | 2.132 | 3.272 |
| Persistent pool, independent peer receives | 2 MiB | 1.609 | 1.864 |
| Persistent pool, independent peer receives | 8 MiB | 1.527 | 2.288 |

Before the pool, the single-stream blocking variants at 512 KiB/2 MiB/8 MiB
reached respectively 1.926/1.497/1.288 GB/s out-of-place; three streams at
512 KiB reached 2.394. Larger chunks, fewer threads, and eliminating every
reduction lock did **not** win here. Per-peer receive concurrency was retained
because serial receives can leave links undrained while waiting for another
peer, especially with the small effective socket buffers on Linux. Separate
physical sockets for the two directions and writev headers were not tested;
headers are already one small send, and payload threads independently use the
two directions of each socket.


Final full sweep: all sizes **8 bytes through 256 MiB**, doubling, `-i 3 -w 1`,
three streams, 512 KiB chunks, verification enabled on every rank. Both LCCL
buffer modes and raw payload verification passed at every size. The old shared
library was saved before changes and selected with `LUDA_LCCL_LIBRARY` for the
before measurements. Both raw runs use the same new socket benchmark; selecting
the old/new library changes only its untimed control collectives.

Selected rows from those full sweeps (GB/s busbw):

| Size | before out | before in | raw before | after out | after in | raw after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 MiB | 1.1914 | 1.1521 | 1.8552 | 1.4640 | 1.6552 | 2.0928 |
| 16 MiB | 1.2934 | 1.2764 | 2.1688 | 1.6569 | 1.3069 | 1.8362 |
| 32 MiB | 1.5460 | 1.3568 | 2.3900 | 1.7229 | 1.9666 | 2.3305 |
| 64 MiB | 1.0271 | 0.7991 | 2.7267 | 0.9918 | 1.8045 | 2.9484 |
| 128 MiB | 0.9940 | 0.9732 | 2.2320 | 1.7259 | 2.4039 | 2.7329 |
| 256 MiB | 1.2916 | 1.1402 | 2.0146 | 2.1521 | 2.2287 | 2.6922 |

At 256 MiB, out-of-place improved **1.2916 → 2.1521 GB/s (1.67×)** and
in-place **1.1402 → 2.2287 GB/s (1.95×)**. The final result is **80%/83%** of
the accompanying **2.6922 GB/s** raw run. Raw before was **2.0146 GB/s**,
illustrating host/run variability; this is not a claim that the C++ changes
accelerated the independent Python payload benchmark. The initial raw probe was
2.8728 GB/s at this size. At 8 bytes, out-of-place latency fell from
2230.44 to 520.72 microseconds. At 64 MiB, out-of-place was essentially unchanged
(1.0271 → 0.9918 GB/s), despite improvement in-place; the full results should be
used instead of extrapolating from the largest row.

Complete pasted stdout, including time, algbw, busbw, both modes, verification,
and exploratory variants: [LCCL-PERF-LINUX.txt](LCCL-PERF-LINUX.txt).

Reproduce a four-process local sweep from the repository root (activate the
Python environment first):

```sh
export OPENBLAS_NUM_THREADS=1 MLX_WORLD_SIZE=4
export LUDA_LCCL_BOOTSTRAP=127.0.0.1:24550
export LCCL_STREAMS=3 LCCL_CHUNK=524288 LCCL_TIMEOUT_S=60
for rank in 0 1 2 3; do
  MLX_RANK=$rank python -m luda.lccl_perf -i 3 -w 1 > /tmp/lccl-$rank.log 2>&1 &
done
wait
cat /tmp/lccl-0.log
# Repeat with --raw-tcp added; run sweeps sequentially, not concurrently.
```

For the next Mac measurement, repeat with `LCCL_CHUNK=524288`, `2097152`, and
`8388608` and stream counts 1/3, using the existing mesh instructions above.
Measure raw TCP and all-reduce under the same load. The retained independent
senders/receivers should allow every TB5 link to progress while CPU reduction
runs, but **>=9 GB/s on the Macs has not been established**. Remaining costs
include CPU reduction on receiver threads, one mutex per reduced chunk,
receive-buffer reads, TCP kernel copies and phase-wide synchronization.


Final validation:

```text
$ .venv-ludacc/bin/python -m pytest tests/test_lccl.py -q
....................................                                     [100%]
36 passed in 42.75s
```

The original 32 tests remain covered. Added raw CLI coverage with 64 KiB chunks
(crossing multiple streams), 64 KiB/8 MiB all-reduce chunk checks, mismatched
chunk configuration rejection, and exact in-place reduce-scatter checks for all
three dtypes/operations. The test port allocator now reserves wildcard addresses,
matching LCCL's listeners; loopback-only reservations caused intermittent
`EADDRINUSE` on this host before communicator setup.

`./lccl/build.sh`, C++17 `-Wall -Wextra -Werror` syntax checking, and C11 public
header syntax checking passed. `train.py`, `gguf.py`, `ludacc`, `metal_rt`,
`luda/lccl.py`, and `luda/dist.py` were not changed.

## Perf round verified on the 4 Macs (Claude, 2026-12-07)
- macOS build broke on `timeval{long,long}` narrowing (suseconds_t is int on macOS); fixed with explicit casts.
- 4-rank f32 all-reduce over the TB5 mesh, busbw: **7.3-7.6 GB/s at 32-128 MB** (was 2.9-3.0), all verified.
  MLX ring at the same moment: 5.4 GB/s -> LCCL is **1.4x the MLX ring**. Raw-TCP ceiling (`--raw-tcp`): 8.7-9.1 GB/s
  -> LCCL at ~83% of the transport ceiling.
- Real training: 4-Mac TC-Mini LoRA with `LUDA_COLLECTIVES=lccl`: same loss curve as the MLX ring run
  (0.2177/0.0261/0.0093, val 0.0077 vs 0.0074), 1,377-1,551 tok/s vs 1,261-1,460 (+6-9%); still bound by the slowest
  GPU (all GPUs shared with TC serving).
