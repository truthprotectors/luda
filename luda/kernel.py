"""CUDA-style custom Metal kernels.

    add = luda.Kernel(
        "add", inputs=["a", "b"], outputs=["out"],
        source='''
            uint i = LUDA_TID_X;
            if (i < n) out[i] = a[i] + b[i];
        ''',
        scalars=["n"],
    )
    (out,) = add[(N,), (256,)](a, b, n=N)

Inside the source you get CUDA-flavoured names:
  LUDA_TID_X/Y/Z   thread_position_in_grid      (blockIdx*blockDim+threadIdx)
  LUDA_LID_X/Y/Z   thread_position_in_threadgroup (threadIdx)
  LUDA_GID_X/Y/Z   threadgroup_position_in_grid   (blockIdx)
  LUDA_BDIM_X/Y/Z  threads_per_threadgroup        (blockDim)
  luda_sync()      threadgroup_barrier            (__syncthreads)
Note: Metal grids count THREADS, not blocks; LUDA takes CUDA-style
(blocks, threads) when you pass blocks=True, otherwise total threads.
"""

from __future__ import annotations

from typing import Sequence

import mlx.core as mx
from . import prof as _prof

_PRELUDE = """
#define LUDA_TID_X thread_position_in_grid.x
#define LUDA_TID_Y thread_position_in_grid.y
#define LUDA_TID_Z thread_position_in_grid.z
#define LUDA_LID_X thread_position_in_threadgroup.x
#define LUDA_LID_Y thread_position_in_threadgroup.y
#define LUDA_LID_Z thread_position_in_threadgroup.z
#define LUDA_GID_X threadgroup_position_in_grid.x
#define LUDA_GID_Y threadgroup_position_in_grid.y
#define LUDA_GID_Z threadgroup_position_in_grid.z
#define LUDA_BDIM_X threads_per_threadgroup.x
#define LUDA_BDIM_Y threads_per_threadgroup.y
#define LUDA_BDIM_Z threads_per_threadgroup.z
#define luda_sync() threadgroup_barrier(mem_flags::mem_threadgroup)
"""

# MLX only declares the thread-position attributes a body actually mentions,
# so keep the raw Metal names visible to its scanner.
_ATTR_FOR = {
    "LUDA_TID": "thread_position_in_grid",
    "LUDA_LID": "thread_position_in_threadgroup",
    "LUDA_GID": "threadgroup_position_in_grid",
    "LUDA_BDIM": "threads_per_threadgroup",
}


def _pad3(t) -> tuple[int, int, int]:
    t = tuple(int(x) for x in (t if isinstance(t, (tuple, list)) else (t,)))
    return (t + (1, 1, 1))[:3]


class Kernel:
    def __init__(
        self,
        name: str,
        inputs: Sequence[str],
        outputs: Sequence[str],
        source: str,
        scalars: Sequence[str] = (),
        header: str = "",
        atomic_outputs: bool = False,
        math_mode: str | None = None,
    ):
        self.name = name
        self.inputs = list(inputs)
        self.scalars = list(scalars)
        self.outputs = list(outputs)
        used = [raw for macro, raw in _ATTR_FOR.items() if macro in source]
        # mention the raw attribute names in a comment so MLX declares them
        body = ("// uses: " + " ".join(used) + "\n" if used else "") + source
        opts = {"math_mode": math_mode} if math_mode else None
        kw = {"compile_options": opts} if opts else {}
        self._k = mx.fast.metal_kernel(
            name=name,
            input_names=self.inputs + self.scalars,
            output_names=self.outputs,
            source=body,
            header=_PRELUDE + header,
            atomic_outputs=atomic_outputs,
            **kw,
        )

    def __getitem__(self, launch):
        grid, block = launch[0], launch[1]
        blocks = len(launch) > 2 and bool(launch[2])
        return _Launch(self, _pad3(grid), _pad3(block), blocks)

    def launch(self, grid, block, *args, blocks=False, **kw):
        return self[grid, block, blocks](*args, **kw)


class _Launch:
    def __init__(self, k: Kernel, grid, block, blocks: bool):
        if blocks:  # CUDA semantics: grid is number of blocks
            grid = tuple(g * b for g, b in zip(grid, block))
        self.k, self.grid, self.block = k, grid, block

    def __call__(
        self,
        *arrays: mx.array,
        output_shapes=None,
        output_dtypes=None,
        template=None,
        init_value=None,
        stream=None,
        **scalars,
    ):
        k = self.k
        if len(arrays) != len(k.inputs):
            raise TypeError(f"{k.name}: expected {len(k.inputs)} arrays, got {len(arrays)}")
        missing = [s for s in k.scalars if s not in scalars]
        if missing:
            raise TypeError(f"{k.name}: missing scalar(s) {missing}")
        ins = list(arrays) + [mx.array(scalars[s]) for s in k.scalars]
        if output_shapes is None:  # default: outputs shaped like first input
            output_shapes = [arrays[0].shape] * len(k.outputs)
        if output_dtypes is None:
            output_dtypes = [arrays[0].dtype] * len(k.outputs)
        kw = dict(
            inputs=ins,
            grid=self.grid,
            threadgroup=self.block,
            output_shapes=output_shapes,
            output_dtypes=output_dtypes,
        )
        if template is not None:
            kw["template"] = template
        if init_value is not None:
            kw["init_value"] = init_value
        if stream is not None:
            kw["stream"] = getattr(stream, "raw", stream)
        if _prof._active_profiler.get() is not None:
            with _prof.kernel_timer(k.name, inputs=ins, grid=self.grid, block=self.block) as timed:
                out = k._k(**kw)
                timed.extend(out)
            return out
        return k._k(**kw)


def kernel(inputs, outputs, scalars=(), header="", **opts):
    """Decorator form: the function returns the Metal body.

    @luda.kernel(inputs=["x"], outputs=["y"], scalars=["n"])
    def relu():
        return "uint i = LUDA_TID_X; if (i < n) y[i] = max(x[i], 0.0f);"
    """

    def wrap(fn):
        return Kernel(fn.__name__, inputs, outputs, fn(), scalars=scalars, header=header, **opts)

    return wrap
