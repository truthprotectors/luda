"""LUDA: CUDA-style compute and multi-Mac training for Apple Silicon.

Layers:
  luda.runtime  device info, streams, memory (the "cudart" of LUDA)
  luda.kernel   write Metal kernels CUDA-style: k[grid, block](a, b)
  luda.dist     multi-Mac process groups, all-reduce, broadcast
  luda.lora     LoRA layers (adapters load in mlx_lm too)
  luda.train    data-parallel LoRA trainer across Mac Studios
  luda.bench    matmul / bandwidth / all-reduce benchmarks
  luda.prof     Event timing + Perfetto/Chrome traces
"""

__version__ = "0.1.0"

__all__ = ["device_info", "is_metal", "memory_stats", "synchronize", "Stream",
           "Kernel", "kernel", "dist", "Event", "Profiler", "profile", "libluda"]

# Keep host-only LCCL tools usable without MLX.
def __getattr__(name):
    from importlib import import_module
    modules = {
        "device_info": "runtime", "is_metal": "runtime", "memory_stats": "runtime",
        "synchronize": "runtime", "Stream": "runtime", "Kernel": "kernel",
        "kernel": "kernel", "Event": "prof", "Profiler": "prof", "profile": "prof",
        "dist": "dist", "libluda": "libluda",
    }
    if name not in modules:
        raise AttributeError(name)
    module = import_module(f".{modules[name]}", __name__)
    value = module if name in ("dist", "libluda") else getattr(module, name)
    for public, source in modules.items():
        if source == modules[name]:
            globals()[public] = module if public in ("dist", "libluda") else getattr(module, public)
    return value
