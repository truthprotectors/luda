"""LUDA runtime: device, stream and memory API (CUDA runtime equivalent)."""

from __future__ import annotations

import os

import platform
import subprocess

import mlx.core as mx


def is_metal() -> bool:
    """True when the Metal GPU is usable (Apple Silicon)."""
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], text=True, timeout=5).strip()
    except Exception:
        return None


def device_info() -> dict:
    """Like cudaGetDeviceProperties: chip, memory, GPU limits."""
    info = {
        "luda_backend": "metal" if is_metal() else "cpu",
        "mlx_version": mx.__version__,
        "machine": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "hostname": platform.node(),
    }
    if is_metal():
        try:
            d = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            info.update({k: (v.decode() if isinstance(v, bytes) else v) for k, v in d.items()})
        except Exception as e:  # pragma: no cover
            info["device_info_error"] = str(e)
        wired = _sysctl("iogpu.wired_limit_mb")
        if wired is not None:
            info["iogpu_wired_limit_mb"] = int(wired)
    chip = _sysctl("machdep.cpu.brand_string")
    if chip:
        info["chip"] = chip
    return info


def memory_stats() -> dict:
    """Active / peak / cache bytes held by LUDA (cudaMemGetInfo-ish)."""
    m = mx if hasattr(mx, "get_active_memory") else mx.metal
    return {
        "active_bytes": m.get_active_memory(),
        "peak_bytes": m.get_peak_memory(),
        "cache_bytes": m.get_cache_memory(),
    }


def reset_peak_memory() -> None:
    (mx if hasattr(mx, "reset_peak_memory") else mx.metal).reset_peak_memory()


def set_memory_limit(nbytes: int) -> int:
    return (mx if hasattr(mx, "set_memory_limit") else mx.metal).set_memory_limit(nbytes)


def synchronize(stream: "Stream | None" = None) -> None:
    """Block until queued GPU work is done (cudaDeviceSynchronize)."""
    mx.synchronize(stream.raw if stream else None) if stream else mx.synchronize()


class Stream:
    """A GPU (or CPU) command stream, like cudaStream_t.

    with luda.Stream() as s:
        y = a @ b          # runs on s
    """

    def __init__(self, device: str = "gpu"):
        dev = mx.gpu if (device == "gpu" and is_metal()) else mx.cpu
        self.raw = mx.new_stream(dev)
        self._ctx = None

    def __enter__(self):
        self._ctx = mx.stream(self.raw)
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)

    def synchronize(self) -> None:
        mx.synchronize(self.raw)


_THERMAL_NAMES = ("nominal", "fair", "serious", "critical")


def thermal_state() -> int:
    """macOS thermal state for this process (no sudo): 0 nominal, 1 fair, 2 serious, 3 critical; -1 unknown.
    Same signal macOS apps use to back off. (powermetrics' "pressure level" is the sudo-only view of it.)"""
    try:
        from Foundation import NSProcessInfo
        return int(NSProcessInfo.processInfo().thermalState())
    except Exception:
        return -1


def thermal_name(state: int) -> str:
    return _THERMAL_NAMES[state] if 0 <= state < len(_THERMAL_NAMES) else "unknown"


def phys_footprint() -> int:
    """This process's physical footprint in bytes (what Activity Monitor / jetsam count: includes Metal buffers and
    compressed pages, unlike MLX's own counters). macOS only; -1 elsewhere. Read via libproc proc_pid_rusage V2."""
    import ctypes
    import sys
    if sys.platform != "darwin":
        return -1
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = ctypes.create_string_buffer(256)
        if lib.proc_pid_rusage(os.getpid(), 2, buf) != 0:      # RUSAGE_INFO_V2
            return -1
        return int.from_bytes(buf.raw[72:80], "little")          # ri_phys_footprint
    except OSError:
        return -1


class MemoryGuard:
    """Kill THIS process if its physical footprint passes `cap_bytes` (checked every `interval` s on a thread).
    A runaway trainer on a shared Mac otherwise grows until macOS jetsams something or hangs (Mac 1 rebooted,
    2026-12-07). Ends the process with a message instead; resume from the last checkpoint."""

    def __init__(self, cap_bytes: int, interval: float = 2.0, label: str = ""):
        import threading
        self.cap, self.interval, self.label, self.peak = cap_bytes, interval, label, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="luda-memguard")

    def start(self):
        if self.cap > 0 and phys_footprint() >= 0:
            self._t.start()
        return self

    def stop(self):
        self._stop.set()

    def _run(self):
        import sys
        while not self._stop.wait(self.interval):
            fp = phys_footprint()
            self.peak = max(self.peak, fp)
            if fp > self.cap:
                sys.stderr.write(f"[luda] {self.label}MEMORY GUARD: footprint {fp / 2**30:.1f} GB > cap "
                                 f"{self.cap / 2**30:.1f} GB - stopping this process to protect the Mac\n")
                sys.stderr.flush()
                os._exit(75)
