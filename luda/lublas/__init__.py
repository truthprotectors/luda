"""GGUF Q4_K/Q6_K GEMM. NumPy codecs import without MLX."""
from .reference import (BLOCK_BYTES, dequantize, quantize, dequantize_q4_k,
                        dequantize_q6_k, quantize_q4_k, quantize_q6_k)


def __getattr__(name):
    if name == 'QuantLinearK':
        from .linear import QuantLinearK
        return QuantLinearK
    if name in ('matmul', 'transpose_matmul'):
        from . import kernels
        return getattr(kernels, name)
    raise AttributeError(name)
