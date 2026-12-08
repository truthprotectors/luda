# LUDA tools status

Implemented the layer 8 Python tools in `docs/CUDA-ANATOMY.md`, following the tools portion of `rd/answers/r2-kimi.md`. This scope covers monitoring, trace analysis, and synchronized MLX launch timing; it does not implement the graph/ICB/MLX C bridge tasks or Metal counter sampling.

## GPU status

```sh
luda smi
luda smi --loop 1
luda smi --json
luda smi --fleet hosts/fleet-tb5.json
luda smi --fleet hosts/fleet-tb5.json --loop 1 --json
```

Local monitoring requires macOS. Fleet monitoring can run on Linux, but a `127.0.0.1` entry queries the local machine and therefore reports a platform error there. Hostfiles use the same list of `{ "ssh": "user@host", "ips": [...] }` objects as `luda launch`; monitoring uses `ssh`, not the data-plane `ips`. Mac 1 (`127.0.0.1`) is queried directly. Remote commands use `LUDA_HOME` (default `/Users/Shared/luda`), its `.venv/bin/python`, and `luda/_entry.py`; `--home`, `--python`, and `--cwd` match launch conventions. Queries run concurrently with timeouts; unreachable hosts retain an error row. No sudo command is executed.

Each snapshot reports chip and GPU cores from `system_profiler`, physical unified memory from `hw.memsize`, and used/wired memory from `vm_stat`. Used means total minus free and speculative pages, including inactive and compressed physical memory; it is not Activity Monitor's app-memory metric. The Metal recommended working set comes from MLX device info. The wired limit is the actual `iogpu.wired_limit_mb` sysctl value.

Utilization comes only from IOAccelerator's `PerformanceStatistics`: `Device Utilization %`, with `Renderer Utilization %` as fallback. GPU memory is `In use system memory`, in bytes. The first accelerator supplies the table fields; JSON preserves every accelerator dictionary separately. Unsupported or missing values are null in JSON and `n/a` in text. Temperature and power are explicitly `n/a (needs sudo powermetrics)`.

Python processes whose arguments mention `luda` or `mlx` are listed as GPU process candidates. This is a `ps` heuristic, not per-process driver accounting. JSON is one object locally, a host-ordered array for a fleet, and one JSON value per refresh line with `--loop`. All memory fields use bytes except `iogpu.wired_limit_mb`; table memory columns use GiB.

## Trace summaries

```sh
luda prof summary runs/x/trace.rank*.json -o runs/x/merged.trace.json
```

The default output is `merged.trace.json`. Shell-expanded paths and quoted glob patterns work. Load the merged file in Perfetto. Input events and per-rank `pid` lanes are preserved, including metadata events. Relative timestamps are not shifted: separate profiler clocks are not synchronized across hosts. Output may not overwrite an input.

The table reports count, mean, p50, and p95 milliseconds for each rank/region, using linearly interpolated percentiles. The straggler is the rank with the highest mean `forward_backward`, compared with the median of the rank means. Each rank's estimated comm wait is its mean `all_reduce` minus the fastest rank's mean. This estimate assumes comparable collectives and does not independently measure network transport. Missing regions yield no invented measurements.

The Linux fixture reconstructs the 14B even-split example in `docs/BUILD-PLAN.md`: Mac 1–4 forward/backward means are 800, 7500, 8100, and 1000 ms. Rank 2 (Mac 3) is slowest, 3850 ms above the 4250 ms rank median. With a 300 ms all-reduce floor, estimated comm waits are 7300, 600, 0, and 7100 ms. Both busy Macs are visible in the region table. These are synthetic fixture traces based on the documented ranges, not original captured traces.

## Kernel timing

```python
from luda.prof import kernel_timer

with kernel_timer(path="kernels.json") as profiler:
    y = kernel[grid, block](x)
```

`luda.profile(path)` and `Profiler.region()` also activate hooks for their duration. `kernel_timer(profiler=p)` targets an existing profiler. Hooks cover `Kernel` dispatch and `QuantLinearK` forward/transposed GEMM. LUBLAS uses `Kernel` internally, so nested wrapper and launch events are expected; do not sum their overlapping durations as exclusive GPU time.

Inputs are evaluated before starting the timer; results are evaluated before stopping it. Events use category `kernel`. Timing is synchronized wall time, including launch/evaluation overhead and possible GPU contention, not hardware counter time. Profiling changes scheduling and should be compared with an unprofiled run. Use eager execution: Python launch hooks do not instrument replay of an `mx.compile` graph and evaluation during compilation/transformation may be unsupported. Do not combine kernel timing with `--compile`.

Hooks are off outside profiling contexts. The disabled launch path performs one context lookup/branch, with no timing context allocation, clock read, `mx.eval`, synchronization, or trace event. Context state is restored after nested scopes and exceptions.

## Validation

`python3 -m pytest tests/test_tools.py -q` exercises saved-text telemetry fixtures, missing metrics, hostfile/SSH behavior, timeouts, JSON refresh, trace merging and percentiles, the 14B imbalance, context restoration, and enabled/disabled launch timing using a fake MLX backend. A real Metal kernel plus LUBLAS forward/backward integration test is skipped on Linux. Live macOS counters and real fleet SSH queries still require validation on the Macs.

## Fleet verification (Claude, 2026-12-07)
- `luda smi` on Mac 1 and `luda smi --fleet hosts/fleet-tb5.json` work: all 4 M3 Ultras, GPU util Mac2 100% / Mac3 72% /
  Mac1+4 0% (TC serving) - exactly the cause of the 14B straggler.
- `luda prof summary` reproduced the analysis on the real 14B traces (rank 1 straggler, 8.1 s vs median; ranks 0/3 wait
  7.3-7.4 s). Added `--gather HOSTFILE`: pulls trace.rank<i>.json from host i over ssh before summarizing.
