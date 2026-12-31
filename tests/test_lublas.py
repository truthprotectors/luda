"""Host codec checks plus Mac-only numerical, VJP, and LoRA integration tests."""
import numpy as np
import pytest
from luda.lublas import BLOCK_BYTES, quantize, dequantize


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('seed', range(4))
def test_random_blocks_gguf(kind, seed):
    from gguf import quants, GGMLQuantizationType
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (103, BLOCK_BYTES[kind]), dtype=np.uint8)
    # All packed fields random, but avoid fp16 NaN/Inf scales. Include signed,
    # zero, subnormal, and large finite fp16 encodings.
    offsets = (0, 2) if kind == 'Q4_K' else (208,)
    for off in offsets:
        bits = rng.integers(0, 65536, 103, dtype=np.uint16)
        bits[(bits & 0x7c00) == 0x7c00] &= 0xfbff
        bits[:6] = [0, 0x8000, 1, 0x8001, 0x7bff, 0xfbff]
        b[:, off:off+2] = bits.astype('<u2').view(np.uint8).reshape(-1, 2)
    got = dequantize(b, kind)
    ref = quants.dequantize(b, getattr(GGMLQuantizationType, kind))
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('shape', [(256,), (3, 512), (2, 3, 256)])
def test_quantizer(kind, shape):
    from gguf import quants, GGMLQuantizationType
    x = np.random.default_rng(12).normal(size=shape).astype(np.float32)
    raw = quantize(x, kind)
    y = dequantize(raw, kind)
    np.testing.assert_array_equal(y, quants.dequantize(raw, getattr(GGMLQuantizationType, kind)))
    assert np.linalg.norm(x-y)/np.linalg.norm(x) < (0.10 if kind == 'Q4_K' else 0.03)
    for value in [0, 1, -1]:
        const = np.full(shape, value, np.float32)
        np.testing.assert_allclose(dequantize(quantize(const, kind), kind), const, atol=0.002)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
def test_invalid(kind):
    with pytest.raises(ValueError):
        quantize(np.zeros((3, 255)), kind)
    with pytest.raises(ValueError):
        quantize(np.full(256, np.nan), kind)
    with pytest.raises(ValueError):
        dequantize(np.zeros(256, np.float32), kind)
    with pytest.raises(ValueError):
        dequantize(np.zeros(BLOCK_BYTES[kind]-1, np.uint8), kind)


@pytest.fixture
def mx():
    mx = pytest.importorskip('mlx.core')
    if not mx.metal.is_available():
        pytest.skip('Metal GPU required')
    mx.set_default_device(mx.gpu)
    return mx


def relative(got, expected, tolerance=1e-3):
    import mlx.core as mx
    got, expected = np.array(got.astype(mx.float32)), np.array(expected.astype(mx.float32))
    error = np.linalg.norm(got-expected)/max(np.linalg.norm(expected), 1e-20)
    assert error < tolerance, f'relative Frobenius error {error}'


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('m', [1, 3, 17, 128, 1000])
@pytest.mark.parametrize('k', [256, 4096, 11008])
@pytest.mark.parametrize('n', [64, 4096])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
def test_metal_products(mx, kind, m, k, n, dtype):
    from luda.lublas import matmul, transpose_matmul
    rng = np.random.default_rng(23)
    raw = quantize(rng.normal(0, 0.1, (n, k)), kind)
    w = mx.array(raw)
    dense = mx.array(dequantize(raw, kind))
    x = mx.array(rng.normal(size=(m, k)).astype('f')).astype(getattr(mx, dtype))
    dy = mx.array(rng.normal(size=(m, n)).astype('f')).astype(getattr(mx, dtype))
    for a, trans, fn in [(x, False, matmul), (dy, True, transpose_matmul)]:
        ref = a.astype(mx.float32) @ (dense if trans else dense.T)
        got = fn(a, w, kind, output_dtype=mx.float32)
        mx.eval(got, ref)
        relative(got, ref)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('m', [8, 9, 17])
def test_edges_and_dtype(mx, kind, m):
    from luda.lublas import matmul, transpose_matmul
    raw = quantize(np.random.default_rng(3).normal(size=(19, 256)), kind)
    w, dense = mx.array(raw), mx.array(dequantize(raw, kind))
    for dtype in [mx.float16, mx.bfloat16, mx.float32]:
        # Sliced inputs exercise the wrapper's contiguous-input handling.
        x = mx.ones((m, 512), dtype=dtype)[:, ::2]
        dy = mx.ones((m, 38), dtype=dtype)[:, ::2]
        for a, fn, ref in [(x, matmul, x.astype(mx.float32) @ dense.T),
                           (dy, transpose_matmul, dy.astype(mx.float32) @ dense)]:
            got = fn(a, w, kind)
            assert got.dtype == dtype
            relative(got, ref.astype(dtype), 4e-3 if dtype == mx.bfloat16 else 1e-3)
    assert matmul(mx.zeros((0, 256)), w, kind).shape == (0, 19)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('m', [3, 17])
def test_vjp_finite_difference(mx, kind, m):
    from luda.lublas import QuantLinearK
    rng = np.random.default_rng(42)
    raw = quantize(rng.normal(0, 0.1, (19, 256)), kind)
    layer = QuantLinearK(mx.array(raw), kind)
    x = mx.array(rng.normal(size=(m, 256)).astype('f'))
    cot = mx.array(rng.normal(size=(m, 19)).astype('f'))
    loss = lambda a: mx.sum(layer(a)*cot)
    grad = mx.grad(loss)(x)
    relative(grad, cot @ mx.array(dequantize(raw, kind)))
    direction = mx.array(rng.normal(size=x.shape).astype('f'))
    eps = 0.01
    fd = (loss(x+eps*direction)-loss(x-eps*direction))/(2*eps)
    analytic = mx.sum(grad*direction)
    np.testing.assert_allclose(float(fd), float(analytic), rtol=1e-3, atol=1e-3)
    assert not layer.trainable_parameters()
    assert layer(x.reshape(1, m, 256)).shape == (1, m, 19)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
def test_lora_trains(mx, kind):
    import mlx.nn as nn
    import mlx.optimizers as optim
    from luda.lora import LoRALinear
    from luda.lublas import QuantLinearK
    mx.random.seed(4)
    raw = quantize(np.random.default_rng(4).normal(0, 0.03, (16, 256)), kind)
    base = QuantLinearK(mx.array(raw), kind)
    model = LoRALinear(base, r=4, scale=1)
    assert model.lora_a.shape == (256, 4)
    x = mx.random.normal((32, 256))
    target = mx.stop_gradient(base(x) + x[:, :4] @ mx.random.normal((4, 16))*0.1)
    def loss(model):
        return mx.mean((model(x)-target)**2)
    initial = float(loss(model))
    vg = nn.value_and_grad(model, loss)
    opt = optim.Adam(learning_rate=0.02)
    for _ in range(100):
        value, grad = vg(model)
        opt.update(model, grad)
        mx.eval(model.parameters(), opt.state, value)
    assert float(loss(model)) < initial*0.1
    np.testing.assert_array_equal(np.array(base.weight), raw)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
def test_mlx_benchmark_decoder(mx, kind):
    from luda.lublas.bench import mlx_dequantize
    raw = quantize(np.random.default_rng(8).normal(size=(7, 512)), kind)
    relative(mlx_dequantize(mx.array(raw), kind), mx.array(dequantize(raw, kind)), 1e-6)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('m,n', [(31, 33), (32, 64), (33, 67), (1, 15), (8, 17), (9, 63), (63, 65), (64, 127), (65, 129)])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
def test_pipeline_and_fragment_edges(mx, kind, m, n, dtype):
    """Exercise both ping-pong slots, super-block changes, and fragment edges."""
    from luda.lublas import matmul, transpose_matmul
    rng = np.random.default_rng(79)
    # Three super-blocks exercise both parity slots repeatedly. Nonuniform
    # rows/chunks expose transposition and coefficient-broadcast mistakes.
    weights = rng.normal(size=(n, 768)).astype('f')
    weights *= np.linspace(0.01, 0.3, n, dtype='f')[:, None]
    raw = quantize(weights, kind)
    packed, dense = mx.array(raw), mx.array(dequantize(raw, kind))
    for trans, fn in [(False, matmul), (True, transpose_matmul)]:
        r = n if trans else 768
        x = mx.array(rng.normal(size=(m, r)).astype('f')).astype(getattr(mx, dtype))
        got = fn(x, packed, kind, output_dtype=mx.float32)
        ref = x.astype(mx.float32) @ (dense if trans else dense.T)
        mx.eval(got, ref)
        relative(got, ref)


@pytest.mark.parametrize('kind', BLOCK_BYTES)
def test_metal_vector_decoder(mx, kind):
    """All packed fields, both Q4 nibble halves, and unaligned Q6 blocks."""
    from luda.kernel import Kernel
    from luda.lublas.kernels import HEADER
    rng = np.random.default_rng(104)
    raw = rng.integers(0, 256, (7, BLOCK_BYTES[kind]*3), dtype=np.uint8)
    blocks = raw.reshape(-1, BLOCK_BYTES[kind])
    for off in ((0, 2) if kind == 'Q4_K' else (208,)):
        blocks[:, off:off+2] = rng.uniform(-0.02, 0.02, len(blocks)).astype('<f2').view('u1').reshape(-1, 2)
    kernel = Kernel('lublas_test_decode4', ['w'], ['out'], r'''
        uint t = thread_position_in_grid.x;
        if (t < COUNT) {
            constexpr uint B = F == 4 ? 144 : 210;
            uint i = (t%64)*4;
            const device uchar* p = w+(t/64)*B;
            float4 v = lb_decode4<F>(p, i, lb_coeff<F>(p, i));
            *reinterpret_cast<device float4*>(out+t*4) = v;
        }
    ''', header=HEADER)
    count = raw.shape[0]*768//4
    got = kernel[((count+127)//128*128, 1, 1), (128, 1, 1)](
        mx.array(raw), template=[('F', 4 if kind == 'Q4_K' else 6), ('COUNT', count)],
        output_shapes=[(7, 768)], output_dtypes=[mx.float32])[0]
    np.testing.assert_allclose(np.array(got), dequantize(raw, kind), rtol=2e-6, atol=2e-6)
    # The paired-nibble GEMV path uses different addressing from decode4.
    # Random packed fields catch sign/high-bit/scale selection errors there too.
    from luda.lublas import matmul
    dense = mx.array(dequantize(raw, kind))
    for dtype in (mx.float16, mx.bfloat16, mx.float32):
        x = mx.array(rng.normal(size=(8, 768)).astype('f')).astype(dtype)
        relative(matmul(x, mx.array(raw), kind, output_dtype=mx.float32),
                 x.astype(mx.float32) @ dense.T, 2e-5)



@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('trans', [False, True])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('bm', [32, 64])
def test_ablation_outputs(mx, kind, trans, dtype, bm):
    """Diagnostics must read every tile and initialize both MMA ping-pong slots."""
    from luda.kernel import Kernel
    from luda.lublas.kernels import HEADER, _ablation_source
    m, n, k = 65, 65, 512
    rng = np.random.default_rng(105)
    raw = quantize(rng.normal(0, 0.03, (n, k)).astype('f'), kind)
    dense = dequantize(raw, kind).astype(np.float16).astype(np.float32)
    r, c = (n, k) if trans else (k, n)
    x = mx.array(rng.normal(0, 0.1, (m, r)).astype('f')).astype(getattr(mx, dtype))
    gx, gy = (c+63)//64, (m+bm-1)//bm
    for mode in ['mma-only', 'staging-only']:
        kernel = Kernel('lublas_test_'+mode.replace('-', '_'), ['x', 'w'], ['out'],
                        _ablation_source(mode, bm), header=HEADER)
        shape = (gx*gy*128,) if mode == 'staging-only' else (m, c)
        got = kernel[(gx*128, gy, 1), (128, 1, 1)](
            x, mx.array(raw), template=[('T', mx.float32), ('S', x.dtype),
                                       ('F', 4 if kind == 'Q4_K' else 6), ('TRANS', trans),
                                       ('M', m), ('N', n), ('K', k)],
            output_shapes=[shape], output_dtypes=[mx.float32])[0]
        if mode == 'mma-only':
            first = dense[:32, :] if trans else dense[:, :32].T
            ref = x[:, :32].astype(mx.float32) @ mx.array(first) * ((r+31)//32)
            relative(got, ref)
        else:
            expected = gx*np.array(x.astype(mx.float32)).sum(dtype=np.float64) + gy*dense.sum(dtype=np.float64)
            np.testing.assert_allclose(np.array(got).sum(dtype=np.float64), expected, rtol=2e-5, atol=2e-4)


@pytest.mark.parametrize('m,c,tile', [
    (1, 4096, (1, 16)), (8, 4096, (1, 16)), (9, 4096, (32, 64)),
    (448, 4096, (32, 64)), (449, 4096, (64, 64)),   # threshold 512 groups (measured, see dispatch.py)
    (512, 4096, (64, 64)), (1024, 4096, (64, 64)),
    (2048, 4096, (64, 64)), (512, 8192, (64, 64)),
])
def test_dispatch_policy(m, c, tile):
    from luda.lublas.dispatch import choose_tile
    assert choose_tile(m, c) == tile


@pytest.mark.parametrize('kind', BLOCK_BYTES)
@pytest.mark.parametrize('m', [1, 8, 33])
def test_compiled_lora_forward_backward(mx, kind, m):
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from luda.lora import LoRALinear
    from luda.lublas import QuantLinearK
    rng = np.random.default_rng(111)
    raw = quantize(rng.normal(0, 0.03, (19, 256)), kind)
    base = QuantLinearK(mx.array(raw), kind)
    model = LoRALinear(base, r=4, scale=0.7)
    # Nonzero B makes both adapter gradients and the x gradient observable.
    model.lora_b = mx.array(rng.normal(0, 0.1, (4, 19)).astype('f'))
    x = mx.array(rng.normal(size=(1, m, 256)).astype('f'))
    compiled_base = mx.compile(base.forward)
    compiled_model = mx.compile(model, inputs=model.state)
    for a in (x, x*0.3+0.2):
        relative(compiled_base(a), base(a), 1e-6)
        relative(compiled_model(a), model(a), 1e-6)

    def loss(model, a):
        return mx.mean(model(a)**2)

    vg = nn.value_and_grad(model, loss)
    def micro_step(a):
        return vg(model, a)
    state = [model.state, mx.random.state]
    compiled_step = mx.compile(micro_step, inputs=state, outputs=state)
    eager_value, eager_grads = micro_step(x)
    value, grads = compiled_step(x)
    np.testing.assert_allclose(np.array(value), np.array(eager_value), rtol=2e-5)
    for (name, got), (ref_name, ref) in zip(tree_flatten(grads), tree_flatten(eager_grads)):
        assert name == ref_name
        relative(got, ref, 2e-5)
    grad_x = mx.grad(lambda a: loss(model, a))
    relative(mx.compile(grad_x, inputs=model.state)(x), grad_x(x), 2e-5)
    # Model state must remain a live compile input after an adapter update.
    model.lora_b = model.lora_b*0.5
    relative(compiled_model(x), model(x), 1e-6)
    np.testing.assert_array_equal(np.array(base.weight), raw)
