"""Unprivileged Apple GPU telemetry; all memory fields are bytes unless named _mb."""
from __future__ import annotations

import json
import math
import platform
import re
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

NA = "n/a (needs sudo powermetrics)"


def _run(argv):
    try:
        return subprocess.check_output(argv, text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_ioreg(text):
    """Read only PerformanceStatistics dictionaries, not similarly named properties."""
    stats = []
    for body in re.findall(r'"PerformanceStatistics"\s*=\s*\{([^}]*)\}', text, re.S):
        values = {k: float(v) for k, v in re.findall(
            r'"([^"]+)"\s*=\s*([0-9]+(?:\.[0-9]+)?)', body)}
        util = values.get("Device Utilization %", values.get("Renderer Utilization %"))
        memory = values.get("In use system memory")
        stats.append({"utilization_percent": util,
                      "gpu_memory_in_use_bytes": int(memory) if memory is not None else None})
    # Apple Silicon normally has one accelerator. Preserve all entries rather than
    # adding percentages or accidentally counting duplicate memory counters twice.
    return stats


def parse_vm_stat(text, total):
    match = re.search(r'page size of (\d+) bytes', text)
    if not match:
        return {"used_bytes": None, "wired_bytes": None}
    page = int(match[1])
    counts = {k.strip(): int(v) for k, v in re.findall(r'^([^:\n]+):\s*(\d+)\.', text, re.M)}
    wired = counts.get("Pages wired down")
    # Used includes inactive and compressed physical pages; free + speculative
    # pages are available. This is not the Activity Monitor app-memory metric.
    free = counts.get("Pages free")
    used = total - page * (free + counts.get("Pages speculative", 0)) if total is not None and free is not None else None
    return {"used_bytes": used, "wired_bytes": wired * page if wired is not None else None}


def parse_processes(text):
    processes = []
    for line in text.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            continue
        pid, comm, args = parts
        if pid.isdigit() and "python" in comm.lower() and re.search(r'luda|mlx', args, re.I):
            processes.append({"pid": int(pid), "command": args})
    return processes


def _integer(text):
    try:
        return int(text)
    except (ValueError, TypeError):
        return None


def snapshot():
    if platform.system() != "Darwin":
        raise RuntimeError("luda smi requires macOS (use --fleet to query Macs)")
    total = _integer(_run(["sysctl", "-n", "hw.memsize"]))
    result = {"hostname": platform.node(), "chip": _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or None,
              "gpu_core_count": None, "total_bytes": total,
              "recommended_working_set_bytes": None,
              "iogpu.wired_limit_mb": _integer(_run(["sysctl", "-n", "iogpu.wired_limit_mb"])),
              "temperature": NA, "power": NA}
    result.update(parse_vm_stat(_run(["vm_stat"]), total))
    try:
        displays = json.loads(_run(["system_profiler", "SPDisplaysDataType", "-json"]))
        gpu = displays["SPDisplaysDataType"][0]
        result["gpu_core_count"] = _integer(gpu.get("sppci_cores"))
        result["chip"] = gpu.get("sppci_model", result["chip"])
    except (ValueError, KeyError, IndexError, TypeError):
        pass
    try:
        import mlx.core as mx
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        result["recommended_working_set_bytes"] = info.get("max_recommended_working_set_size")
    except (ImportError, RuntimeError, AttributeError):
        pass
    stats = parse_ioreg(_run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"]))
    result["accelerators"] = stats
    result.update(stats[0] if stats else {"utilization_percent": None, "gpu_memory_in_use_bytes": None})
    result["processes"] = parse_processes(_run(["ps", "-axo", "pid=,comm=,args="]))
    return result


def fleet_snapshot(path, home, python=None, cwd=None):
    with open(path) as f:
        hosts = json.load(f)
    if not isinstance(hosts, list) or not hosts:
        raise ValueError("hostfile must be a nonempty mlx.launch list of hosts")
    addresses = [host["ssh"] for host in hosts]
    if any(not isinstance(host, str) or not host or host.startswith("-") for host in addresses):
        raise ValueError("invalid SSH host")

    def query(host):
        try:
            if host in ("127.0.0.1", "localhost", "::1"):
                row = snapshot()
            else:
                argv = [python or f"{home}/.venv/bin/python", f"{home}/luda/_entry.py", "smi", "--json"]
                command = f"cd {shlex.quote(cwd or home)} && exec {shlex.join(argv)}"
                raw = subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                                               host, command], text=True, timeout=60)
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("remote smi did not return an object")
            return {**row, "host": host}
        except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
            return {"host": host, "error": str(exc)}

    with ThreadPoolExecutor(max_workers=min(16, len(addresses))) as pool:
        return list(pool.map(query, addresses))


def format_table(rows):
    def val(row, key):
        value = row.get(key)
        return "n/a" if value is None else str(value)

    def gib(row, key):
        value = row.get(key)
        return "n/a" if value is None else f"{value / 2**30:.2f}"

    lines = ["HOST  CHIP  CORES  UTIL%  RAM used/total GiB  WIRED GiB  GPU GiB  METAL WS GiB  iogpu.wired_limit_mb  TEMPERATURE  POWER"]
    for row in rows:
        host = row.get("host", row.get("hostname", "local"))
        if "error" in row:
            lines.append(f"{host}  ERROR: {row['error']}")
            continue
        lines.append(f"{host}  {val(row, 'chip')}  {val(row, 'gpu_core_count')}  {val(row, 'utilization_percent')}  "
                     f"{gib(row, 'used_bytes')}/{gib(row, 'total_bytes')}  {gib(row, 'wired_bytes')}  "
                     f"{gib(row, 'gpu_memory_in_use_bytes')}  {gib(row, 'recommended_working_set_bytes')}  "
                     f"{val(row, 'iogpu.wired_limit_mb')}  {NA}  {NA}")
    lines.append("GPU process candidates (Python args contain luda/mlx; GPU activity is not verified):")
    for row in rows:
        host = row.get("host", row.get("hostname", "local"))
        for proc in row.get("processes", []):
            lines.append(f"  {host}  {proc['pid']}  {proc['command']}")
    return "\n".join(lines)


def run(args):
    if args.loop is not None and (args.loop <= 0 or not math.isfinite(args.loop)):
        raise ValueError("--loop must be a positive finite interval")
    try:
        while True:
            data = fleet_snapshot(args.fleet, args.home, args.python, args.cwd) if args.fleet else snapshot()
            print(json.dumps(data) if args.json else format_table(data if isinstance(data, list) else [data]), flush=True)
            if args.loop is None:
                return
            time.sleep(args.loop)
    except KeyboardInterrupt:
        return
