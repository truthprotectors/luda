"""Timing and tracing (cudaEvent / Nsight-lite).

v0 measures at synchronization points: an Event records the wall clock right after its
stream has finished all queued work, so elapsed time covers exactly the GPU work between
two events (plus ~10-50 us sync overhead). libluda will replace this with GPU counter
timestamps (MTLCounterSampleBuffer); the API stays the same.

    start, end = luda.Event(), luda.Event()
    start.record(); y = a @ b; mx.eval(y); end.record()
    ms = start.elapsed_ms(end)

    with luda.profile("trace.json") as p:
        with p.region("forward"): ...
    # open trace.json in https://ui.perfetto.dev or chrome://tracing
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import glob
import math
import statistics

try:
    import mlx.core as mx
except ImportError:
    mx = None

_active_profiler = ContextVar("luda_kernel_profiler", default=None)


class Event:
    def __init__(self):
        self.t = None

    def record(self, stream=None) -> "Event":
        raw = getattr(stream, "raw", stream)
        mx.synchronize(raw) if raw is not None else mx.synchronize()
        self.t = time.perf_counter_ns()
        return self

    def elapsed_ms(self, end: "Event") -> float:
        if self.t is None or end.t is None:
            raise RuntimeError("both events must be recorded")
        return (end.t - self.t) / 1e6


class Profiler:
    def __init__(self, path: str | None = None):
        self.path, self.events, self._t0 = path, [], time.perf_counter_ns()
        self.pid = int(os.environ.get("MLX_RANK", "0"))  # one lane per Mac in multi-Mac traces

    @contextmanager
    def region(self, name: str, sync: bool = True, kernels: bool = True, **args):
        """Time a region. kernels=False keeps per-kernel hooks OFF inside it: those hooks mx.eval every kernel's
        inputs/outputs, which inside value_and_grad defeats gradient checkpointing and keeps every activation
        alive (30B model, 3k tokens: 20 GB -> 108/204 GB per rank)."""
        if sync:
            mx.synchronize()
        t = time.perf_counter_ns()
        token = _active_profiler.set(self if kernels else None)
        try:
            yield
        finally:
            _active_profiler.reset(token)
            if sync:
                mx.synchronize()
            e = time.perf_counter_ns()
            self.events.append({"name": name, "cat": "luda", "ph": "X", "pid": self.pid,
                                "tid": threading.get_ident() % 100000,
                                "ts": (t - self._t0) / 1e3, "dur": (e - t) / 1e3, "args": args})

    def summary(self) -> dict:
        out = {}
        for ev in self.events:
            s = out.setdefault(ev["name"], {"count": 0, "total_ms": 0.0})
            s["count"] += 1
            s["total_ms"] += ev["dur"] / 1e3
        for s in out.values():
            s["mean_ms"] = s["total_ms"] / s["count"]
        return out

    def save(self, path: str | None = None) -> str:
        path = path or self.path or "luda-trace.json"
        with open(path, "w") as f:
            json.dump({"traceEvents": self.events, "displayTimeUnit": "ms"}, f)
        return path


@contextmanager
def profile(path: str | None = None):
    p = Profiler(path)
    token = _active_profiler.set(p)
    try:
        yield p
    finally:
        _active_profiler.reset(token)
        if path:
            p.save(path)


@contextmanager
def kernel_timer(name=None, *, inputs=(), profiler=None, path=None, **args):
    """Enable scoped timing, or time one launch when a profiler is active.

    ``with kernel_timer(path="kernels.json") as p: ...`` enables hooks.
    Named hooks append results to the yielded list. Inputs are evaluated before
    timing, outputs before stopping. These are intrusive wall timings, not Metal
    counter timestamps. Use eager execution outside mx.compile tracing.
    profile() and Profiler.region() also enable hooks in their scope.
    """
    if name is None:
        p = profiler or _active_profiler.get() or Profiler(path)
        token = _active_profiler.set(p)
        try:
            yield p
        finally:
            _active_profiler.reset(token)
            if path:
                p.save(path)
        return
    p = _active_profiler.get()
    outputs = []
    if p is None:
        yield outputs
        return
    if mx is None:
        raise RuntimeError("kernel timing requires MLX")
    mx.eval(*inputs)
    start = time.perf_counter_ns()
    yield outputs
    mx.eval(*outputs)
    end = time.perf_counter_ns()
    p.events.append({"name": name, "cat": "kernel", "ph": "X", "pid": p.pid,
                     "tid": threading.get_ident() % 100000,
                     "ts": (start - p._t0) / 1e3, "dur": (end - start) / 1e3,
                     "args": args})


def _percentile(values, fraction):
    values = sorted(values)
    index = (len(values) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def summarize_traces(paths, output="merged.trace.json"):
    """Merge relative clocks unchanged; pid is the MLX rank in LUDA traces."""
    files = sorted({str(Path(p)) for pattern in paths for p in (glob.glob(str(pattern)) or [str(pattern)])})
    if not files:
        raise ValueError("no trace files supplied")
    if str(Path(output).resolve()) in {str(Path(p).resolve()) for p in files}:
        raise ValueError("merged output must not overwrite an input trace")
    events, durations = [], {}
    for path in files:
        with open(path) as f:
            doc = json.load(f)
        source = doc if isinstance(doc, list) else doc["traceEvents"]
        for original in source:
            ev = dict(original)
            if ev.get("ph") == "X":
                rank = int(ev.get("pid", 0))
                duration = float(ev["dur"]) / 1000
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError(f"invalid duration in {path}")
                durations.setdefault((rank, ev["name"]), []).append(duration)
            events.append(ev)
    rows = []
    for (rank, name), values in sorted(durations.items()):
        rows.append({"rank": rank, "region": name, "count": len(values),
                     "mean_ms": statistics.mean(values), "p50_ms": _percentile(values, .5),
                     "p95_ms": _percentile(values, .95)})
    forward = {r["rank"]: r["mean_ms"] for r in rows if r["region"] == "forward_backward"}
    reduce = {r["rank"]: r["mean_ms"] for r in rows if r["region"] == "all_reduce"}
    straggler = None
    if forward:
        rank = max(forward, key=forward.get)
        median = statistics.median(forward.values())
        straggler = {"rank": rank, "mean_ms": forward[rank], "median_ms": median,
                     "excess_ms": forward[rank] - median,
                     "excess_percent": (forward[rank] / median - 1) * 100 if median else None}
    wait = {rank: duration - min(reduce.values()) for rank, duration in reduce.items()}
    merged = {"traceEvents": events, "displayTimeUnit": "ms",
              "otherData": {"clock_note": "Per-rank relative clocks; not synchronized across hosts",
                            "sources": files}}
    with open(output, "w") as f:
        json.dump(merged, f)
    return {"regions": rows, "straggler": straggler, "comm_wait_ms": wait, "output": str(output)}


def format_summary(summary):
    lines = ["RANK  REGION  COUNT  MEAN ms  P50 ms  P95 ms"]
    for row in summary["regions"]:
        lines.append(f"{row['rank']:4}  {row['region']}  {row['count']}  "
                     f"{row['mean_ms']:.3f}  {row['p50_ms']:.3f}  {row['p95_ms']:.3f}")
    s = summary["straggler"]
    if s:
        pct = f" ({s['excess_percent']:.1f}%)" if s['excess_percent'] is not None else ""
        lines.append(f"Straggler: rank {s['rank']} forward_backward mean {s['mean_ms']:.3f} ms; "
                     f"+{s['excess_ms']:.3f} ms{pct} vs rank median {s['median_ms']:.3f} ms")
    else:
        lines.append("Straggler: n/a (no forward_backward regions)")
    for rank, wait in sorted(summary["comm_wait_ms"].items()):
        lines.append(f"Rank {rank} comm wait: {wait:.3f} ms (mean all_reduce minus fastest rank mean)")
    lines.append(f"Merged trace: {summary['output']} (per-rank relative clocks; open in Perfetto)")
    return "\n".join(lines)


def gather_traces(hostfile: str, traces: list) -> list:
    """Each rank writes its trace on its own Mac. With an mlx.launch hostfile, fetch trace.rank<i>.json from host i
    (over ssh, same absolute or LUDA-relative path) next to the local files. `traces` may be one rank's path or a
    glob already expanded by the shell; the rank-0 path decides the directory."""
    import json as _json
    import re
    import subprocess
    from pathlib import Path as _P
    hosts = _json.load(open(hostfile))
    base = _P(traces[0])
    m = re.match(r"(.*)\.rank\d+\.json$", base.name)
    if not m:
        raise ValueError("expected a trace.rank<i>.json path")
    out = []
    for i, h in enumerate(hosts):
        dst = base.with_name(f"{m.group(1)}.rank{i}.json")
        if not dst.exists() and h["ssh"] not in ("127.0.0.1", "localhost", "::1"):
            src = dst if dst.is_absolute() else _P.cwd() / dst
            data = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", h["ssh"],
                                            f"cat {str(src)!r}"], timeout=120)
            dst.write_bytes(data)
        if dst.exists():
            out.append(str(dst))
    return out
