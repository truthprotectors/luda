"""Frozen GGUF linear layer with an activation-only custom VJP."""
import mlx.core as mx
import mlx.nn as nn
from .. import prof as _prof
from .reference import BLOCK_BYTES, format_name
from .kernels import matmul, transpose_matmul


class QuantLinearK(nn.Module):
    def __init__(self, blocks, kind='Q4_K'):
        super().__init__()
        self.kind = format_name(kind)
        if blocks.ndim != 2 or blocks.dtype != mx.uint8:
            raise ValueError('blocks must be a rank-2 uint8 MLX array')
        if not blocks.shape[0] or not blocks.shape[1] or blocks.shape[1] % BLOCK_BYTES[self.kind]:
            raise ValueError('expected nonempty rows of whole GGUF blocks')
        self.weight = blocks
        self.input_dims = blocks.shape[1] // BLOCK_BYTES[self.kind]*256
        self.output_dims = blocks.shape[0]
        self.freeze()

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        """Traceable forward; all Python decisions use static shapes/types.

        LoRALinear composes its adapter matmuls with this activation-only VJP,
        so mx.compile can trace both forward and the training micro-step.
        """
        if x.ndim < 1 or x.shape[-1] != self.input_dims:
            raise ValueError('incorrect activation last dimension')
        # The packed weight is a captured, stopped constant, never a differentiable
        # custom-function argument. Build the closure per call so load_weights works.
        w = mx.stop_gradient(self.weight)
        kind = self.kind

        @mx.custom_function
        def linear(a):
            if _prof._active_profiler.get() is not None:
                with _prof.kernel_timer(f"lublas_{kind}_gemm", inputs=(a, w)) as timed:
                    out = matmul(a, w, kind)
                    timed.append(out)
                return out
            return matmul(a, w, kind)

        @linear.vjp
        def linear_vjp(primals, cotangent, output):
            # MLX passes a one-argument function's primal as the array itself, not a 1-tuple.
            a = primals[0] if isinstance(primals, (tuple, list)) else primals
            if _prof._active_profiler.get() is not None:
                with _prof.kernel_timer(f"lublas_{kind}_transpose_gemm", inputs=(cotangent, w)) as timed:
                    out = transpose_matmul(cotangent, w, kind, output_dtype=a.dtype)
                    timed.append(out)
                return out
            return transpose_matmul(cotangent, w, kind, output_dtype=a.dtype)

        flat = x.reshape(-1, self.input_dims)
        return linear(flat).reshape(*x.shape[:-1], self.output_dims)
