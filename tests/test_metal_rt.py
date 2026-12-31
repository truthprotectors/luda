"""ludacc kernels executed on the Apple GPU (skipped where Metal is unavailable)."""
import sys
from pathlib import Path

import numpy as np
import pytest

K = Path(__file__).parent / "ludacc" / "kernels"
pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")


@pytest.fixture(scope="module")
def rt():
    pytest.importorskip("Metal")
    from luda import metal_rt
    return metal_rt


def test_vector_add(rt):
    n = 1 << 20
    a, b = np.random.rand(n).astype(np.float32), np.random.rand(n).astype(np.float32)
    out = np.zeros(n, np.float32)
    ms = rt.load_cu(K / "vector_add.cu")["vector_add"][(n // 256,), (256,)](a, b, out)
    assert np.allclose(out, a + b) and ms > 0


def test_saxpy_scalars_in_cuda_order(rt):
    n = 10_000
    x, y = np.random.rand(n).astype(np.float32), np.random.rand(n).astype(np.float32)
    ref = 2.5 * x + y
    rt.load_cu(K / "saxpy.cu")["saxpy"][((n + 255) // 256,), (256,)](x, np.float32(2.5), y, n)
    assert np.allclose(y, ref, rtol=1e-6)        # tail block guarded by `if (i < n)`


def test_index_2d_griddim(rt):
    w, h = 64, 32
    out = np.zeros(w * h, np.uint32)
    rt.load_cu(K / "index_2d.cu")["index_2d"][(w // 16, h // 8), (16, 8)](out, w)
    assert (out == (w // 16) * (h // 8)).all()


def test_shared_memory_reduction(rt):
    blocks = 512
    x = np.random.rand(blocks * 256).astype(np.float32)
    out = np.zeros(blocks, np.float32)
    rt.load_cu(K / "reduction.cu")["reduction"][(blocks,), (256,)](x, out)
    assert np.allclose(out, x.reshape(blocks, 256).sum(1), rtol=1e-5)


def test_math_half_float4(rt):
    n = 100
    h = (np.random.rand(n) + 0.5).astype(np.float16)
    out = np.zeros((n, 4), np.float32)
    w = (1.5, 0.0, 0.0, 0.0)
    rt.load_cu(K / "math_types.cu")["math_types"][(1,), (128,)](h, out, 7, w, np.float16(0.25), n)
    x = h.astype(np.float32) + np.float32(0.25)
    ref = np.stack([np.sqrt(x), np.exp(x), np.log(x), x * 1.5 + np.minimum(x, np.maximum(x, 1.0))], 1)
    assert np.allclose(out, ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize('name', ['dynamic_shared', 'helper_shared'])
def test_new_shared_reductions(rt, name):
    blocks, threads = 7, 256
    x = np.random.default_rng(42).normal(size=blocks * threads).astype(np.float32)
    out = np.zeros(blocks, np.float32)
    shared = threads * 4 + 1 if name == 'dynamic_shared' else 0  # exercises rounding
    rt.load_cu(K / (name + '.cu'))[name][blocks, threads, shared](x, out)
    np.testing.assert_allclose(out, x.reshape(blocks, threads).sum(1), rtol=1e-5, atol=1e-5)


def test_helper_dynamic(rt):
    x = np.arange(5 * 64, dtype=np.float32)
    out = np.zeros_like(x)
    rt.load_cu(K / 'helper_dynamic.cu')['helper_dynamic'][5, 64, 256](x, out)
    np.testing.assert_array_equal(out.reshape(5, 64), x.reshape(5, 64)[:, ::-1])


def test_warp_shuffle_reduction(rt):
    x = np.random.default_rng(7).random(9 * 128, dtype=np.float32)
    out = np.zeros(x.size // 32, np.float32)
    k = rt.load_cu(K / 'warp_reduce.cu')['warp_reduce']
    k[9, 128](x, out)
    np.testing.assert_allclose(out, x.reshape(-1, 32).sum(1), rtol=1e-5)
    for block in (31, 33, (32, 2)):
        with pytest.raises(ValueError, match='1D blocks divisible by 32'):
            k[1, block](x, out)


def test_warp_votes_and_ballot_count(rt):
    x = np.random.default_rng(9).integers(-1, 2, size=(8, 32), dtype=np.int32)
    x[0] = 0
    x[1] = 1
    out = np.zeros((8, 32, 3), np.uint32)
    rt.load_cu(K / 'warp_votes.cu')['warp_votes'][2, 128](x, out)
    predicate = x != 0
    masks = np.sum(predicate.astype(np.uint64) << np.arange(32, dtype=np.uint64), axis=1).astype(np.uint32)
    np.testing.assert_array_equal(out[:, :, 0], np.broadcast_to(masks[:, None], (8, 32)))
    np.testing.assert_array_equal(out[:, :, 1], np.broadcast_to(predicate.any(1)[:, None], (8, 32)))
    np.testing.assert_array_equal(out[:, :, 2], np.broadcast_to(predicate.all(1)[:, None], (8, 32)))
    np.testing.assert_array_equal([int(mask).bit_count() for mask in out[:, 0, 0]], predicate.sum(1))


def test_all_shuffle_lanes_widths_and_boundaries(rt):
    k = rt.load_cu(K / 'warp_widths.cu')['warp_widths']
    lanes = np.arange(32, dtype=np.int64)
    # Includes cross-subgroup XOR, every source lane, negative indexed source,
    # and oversized deltas. Check multiple warps and blocks, not just warp zero.
    for selector in [-1, *range(34), 63, 64, 2**31 - 1]:
        out = np.zeros((4, 32, 24), np.uint32)
        k[2, 64](out, selector)
        ref = np.empty((32, 24), np.uint32)
        for j, width in enumerate((1, 2, 4, 8, 16, 32)):
            local = lanes & (width - 1)
            base = lanes - local
            xor = lanes ^ (selector & 0xffffffff)
            delta = selector & 0xffffffff
            ref[:, j * 4] = base + (selector & (width - 1))
            ref[:, j * 4 + 1] = np.where(xor < base + width, xor, lanes)
            ref[:, j * 4 + 2] = np.where(local + delta < width, lanes + delta, lanes)
            ref[:, j * 4 + 3] = np.where(delta <= local, lanes - delta, lanes)
        np.testing.assert_array_equal(out, np.broadcast_to(ref, out.shape))


def test_syncwarp_shared_exchange(rt):
    x = np.arange(4 * 128, dtype=np.int32)
    out = np.zeros_like(x)
    rt.load_cu(K / 'warp_exchange.cu')['warp_exchange'][4, 128](x, out)
    np.testing.assert_array_equal(out.reshape(-1, 32), x.reshape(-1, 32)[:, ::-1])


def test_dynamic_shared_launch_limits(rt):
    k = rt.load_cu(K / 'dynamic_shared.cu')['dynamic_shared']
    x, out = np.zeros(256, np.float32), np.zeros(1, np.float32)
    with pytest.raises(ValueError, match='positive shared_bytes'):
        k[1, 256](x, out)
    with pytest.raises(ValueError, match='device limit'):
        k[1, 256, rt.device().maxThreadgroupMemoryLength() + 1](x, out)
