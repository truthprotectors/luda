"""Portable GGUF K-block codecs. Quantizers are test fixtures, not llama.cpp optimizers."""
import numpy as np

BLOCK_BYTES = {"Q4_K": 144, "Q6_K": 210}


def format_name(kind):
    name = getattr(kind, 'name', kind)
    if name not in BLOCK_BYTES:
        raise ValueError(f"expected Q4_K or Q6_K, got {kind!r}")
    return name


def _blocks(raw, kind):
    raw = np.asarray(raw)
    size = BLOCK_BYTES[kind]
    if raw.dtype != np.uint8 or raw.ndim < 1 or raw.shape[-1] % size:
        raise ValueError(f"expected uint8 rows containing whole {size}-byte blocks")
    return raw.reshape(-1, size), (*raw.shape[:-1], raw.shape[-1] // size * 256)


def _half(b, offset):
    return b[:, offset:offset+2].copy().view('<f2').astype(np.float32)


def dequantize(raw, kind):
    """Decode little-endian packed rows to float32, preserving leading dimensions."""
    kind = format_name(kind)
    b, shape = _blocks(raw, kind)
    out = np.empty((len(b), 256), np.float32)
    if kind == 'Q4_K':
        d, dm, s = _half(b, 0), _half(b, 2), b[:, 4:16]
        for g in range(8):
            sc = s[:, g] & 63 if g < 4 else (s[:, g+4] & 15) | ((s[:, g-4] >> 6) << 4)
            mn = s[:, g+4] & 63 if g < 4 else (s[:, g+4] >> 4) | ((s[:, g] >> 6) << 4)
            q = (b[:, 16+(g//2)*32:16+(g//2+1)*32] >> (4*(g%2))) & 15
            out[:, g*32:(g+1)*32] = (d * sc[:, None]) * q - dm * mn[:, None]
    else:
        d = _half(b, 208)
        scales = b[:, 192:208].view(np.int8).astype(np.float32)
        for i in range(256):
            h, j = divmod(i, 128)
            lane, quarter = j % 32, j // 32
            lo = (b[:, h*64 + lane + (quarter%2)*32] >> (4*(quarter//2))) & 15
            hi = (b[:, 128+h*32+lane] >> (2*quarter)) & 3
            q = (lo | (hi << 4)).astype(np.int16) - 32
            out[:, i] = (d[:, 0] * scales[:, i//16]) * q
    return out.reshape(shape)


def quantize(weights, kind):
    """Simple two-level min/max quantization for tests; finite float32 input only.

    Produces valid GGUF bytes, but does not reproduce llama.cpp's fitted quantizer.
    """
    kind = format_name(kind)
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim < 1 or w.shape[-1] % 256 or not np.isfinite(w).all():
        raise ValueError('finite weights with last dimension divisible by 256 required')
    v = w.reshape(-1, 256)
    b = np.zeros((len(v), BLOCK_BYTES[kind]), np.uint8)
    def put_half(offset, values):
        h = values.astype('<f2')
        if not np.isfinite(h).all():
            raise ValueError('block scale overflows fp16')
        b[:, offset:offset+2] = h.reshape(-1, 1).view(np.uint8)
        return h.astype(np.float32)
    def divide(a, z):
        return np.divide(a, z, out=np.zeros_like(a), where=z != 0)
    if kind == 'Q4_K':
        groups = v.reshape(-1, 8, 32)
        mins = np.maximum(-groups.min(-1), 0)
        scales = (np.maximum(groups.max(-1), 0) + mins) / 15
        d = put_half(0, scales.max(-1)/63)
        dm = put_half(2, mins.max(-1)/63)
        sc = np.clip(np.rint(divide(scales, d[:, None])), 0, 63).astype(np.uint8)
        mn = np.clip(np.rint(divide(mins, dm[:, None])), 0, 63).astype(np.uint8)
        b[:, 4:8] = sc[:, :4] | ((sc[:, 4:] >> 4) << 6)
        b[:, 8:12] = mn[:, :4] | ((mn[:, 4:] >> 4) << 6)
        b[:, 12:16] = (sc[:, 4:] & 15) | ((mn[:, 4:] & 15) << 4)
        q = np.clip(np.rint(divide(groups + (dm[:, None]*mn)[..., None],
                                  (d[:, None]*sc)[..., None])), 0, 15).astype(np.uint8)
        b[:, 16:] = (q[:, 0::2] | (q[:, 1::2] << 4)).reshape(-1, 128)
    else:
        groups = v.reshape(-1, 16, 16)
        scales = np.abs(groups).max(-1)/31
        d = put_half(208, scales.max(-1)/127)
        sc = np.clip(np.rint(divide(scales, d[:, None])), 0, 127).astype(np.int8)
        b[:, 192:208] = sc.view(np.uint8)
        q = (np.clip(np.rint(divide(groups, (d[:, None]*sc)[..., None])), -32, 31)
             .astype(np.int16) + 32).astype(np.uint8).reshape(-1, 256)
        for i in range(256):
            h, j = divmod(i, 128)
            lane, quarter = j % 32, j // 32
            b[:, h*64+lane+(quarter%2)*32] |= (q[:, i] & 15) << (4*(quarter//2))
            b[:, 128+h*32+lane] |= (q[:, i] >> 4) << (2*quarter)
    return b.reshape(*w.shape[:-1], w.shape[-1]//256*BLOCK_BYTES[kind])


def dequantize_q4_k(raw):
    return dequantize(raw, 'Q4_K')


def dequantize_q6_k(raw):
    return dequantize(raw, 'Q6_K')


def quantize_q4_k(weights):
    return quantize(weights, 'Q4_K')


def quantize_q6_k(weights):
    return quantize(weights, 'Q6_K')
