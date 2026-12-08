"""Mac integration suite. Reuse every prototype kernel/reference test unchanged."""
import ctypes as C
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform != 'darwin' or not (ROOT / 'libluda/libluda.dylib').exists(),
    reason='requires macOS and built libluda.dylib',
)
# Import the test functions, including their parametrization, but replace the rt
# fixture. This ensures future prototype kernels automatically cover libluda too.
spec = importlib.util.spec_from_file_location('_libluda_reference_tests', Path(__file__).with_name('test_metal_rt.py'))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
globals().update({name: value for name, value in vars(reference).items() if name.startswith('test_')})


@pytest.fixture(scope='module')
def rt():
    from luda import libluda
    libluda.device()
    return libluda


@pytest.fixture(scope='module')
def increment(rt):
    msl = '''#include <metal_stdlib>
using namespace metal;
struct Args { uint n; };
kernel void increment(device uint *x [[buffer(0)]], constant Args &a [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { if (i < a.n) x[i] += 1; }
'''
    abi = {'abi_version': 1, 'kernels': [{
        'entry': 'increment', 'pointers': [{'name': 'x', 'type': 'uint', 'access': 'read_write',
                                           'argument_index': 0, 'buffer': 0, 'alignment': 4}],
        'scalar_buffer': {'buffer': 1, 'size': 4, 'alignment': 4, 'fields': [
            {'name': 'n', 'type': 'uint', 'argument_index': 1, 'offset': 0, 'size': 4, 'alignment': 4}]},
        'dynamic_shared_alignment': None, 'required_simd_width': None,
    }]}
    with rt.Module(msl, abi) as mod:
        yield mod['increment']


def test_10000_launches_157_command_buffers(rt, increment):
    expected = np.zeros(128, np.uint32)
    with rt.Buffer.from_numpy(expected) as buf:
        rt.synchronize()
        before = rt.debug_command_buffer_count()
        for _ in range(10000):
            increment.enqueue(1, 128, buf, expected.size)
        rt.synchronize()
        assert rt.debug_command_buffer_count() - before == 157
        buf.copy_to(expected)
        np.testing.assert_array_equal(expected, np.full(128, 10000, np.uint32))


def test_two_stream_event_ordering(rt, increment):
    out = np.zeros(128, np.uint32)
    with rt.Buffer.from_numpy(out) as buf, rt.Stream() as a, rt.Stream() as b, rt.Event() as event:
        # Ping-pong on separate queues; record flushes partially filled batches.
        for _ in range(20):
            for _ in range(17):
                increment.enqueue(1, 128, buf, out.size, stream=a)
            event.record(a)
            b.wait_event(event)
            for _ in range(19):
                increment.enqueue(1, 128, buf, out.size, stream=b)
            event.record(b)  # re-record must not change b's already encoded wait
            a.wait_event(event)
        a.synchronize()
        b.synchronize()
        assert a.query() and b.query() and event.query()
        buf.copy_to(out)
        np.testing.assert_array_equal(out, np.full(128, 20 * 36, np.uint32))


def test_timestamps_positive_and_monotonic(rt, increment):
    out = np.zeros(128, np.uint32)
    with rt.Buffer.from_numpy(out) as buf, rt.Event() as origin, rt.Event() as end:
        origin.record()
        previous = 0
        for _ in range(1000):
            increment.enqueue(1, 128, buf, out.size)
            end.record().synchronize()
            try:
                elapsed = origin.elapsed_time(end)
            except rt.LudaError as exc:
                assert exc.code == rt.PROFILING_DISABLED
                pytest.skip('Metal command-buffer GPU timestamps unavailable')
            assert elapsed > previous
            previous = elapsed


def test_empty_event_boundaries(rt):
    with rt.Event() as a, rt.Event() as b:
        a.record()
        b.record().synchronize()
        try:
            assert a.elapsed_time(b) > 0
        except rt.LudaError as exc:
            assert exc.code == rt.PROFILING_DISABLED


def test_memory_offsets_overlap_and_bounds(rt, increment):
    original = np.arange(130, dtype=np.uint32)
    with rt.Buffer.from_numpy(original) as buf, buf.view(4, 128 * 4) as view:
        increment.enqueue(1, 128, view, 128)
        actual = np.empty_like(original)
        buf.copy_to(actual)
        expected = original.copy()
        expected[1:129] += 1
        np.testing.assert_array_equal(actual, expected)
        api = rt._api()
        rt._check(api.luMemcpy(buf.ptr + 4, buf.ptr, 129 * 4, 3, None))
        buf.copy_to(actual)
        expected[1:] = expected[:-1].copy()
        np.testing.assert_array_equal(actual, expected)
        assert api.luMemcpy(buf.ptr + 4, buf.ptr, buf.nbytes, 3, None) == -1
        assert api.luMemFree(buf.ptr + 4) == -1
        view.memset(0)
        buf.copy_to(actual)
        assert (actual[1:129] == 0).all()
        free, total = C.c_size_t(), C.c_size_t()
        rt._check(api.luMemGetInfo(C.byref(free), C.byref(total)))
        assert 0 <= free.value <= total.value and total.value > 0


def test_invalid_handles_and_oversized_block(rt, increment):
    api = rt._api()
    bad = C.c_void_p(0x12345)
    assert api.luStreamSynchronize(bad) == -7
    assert api.luEventQuery(bad) == -12
    assert api.luModuleUnload(bad) == -5
    assert api.luFunctionDestroy(bad) == -6
    assert api.luCtxSetCurrent(bad) == -10
    assert api.luDeviceGetName(C.byref(C.c_char_p()), bad) == -11
    assert api.luLaunchKernel(bad, rt.Dim3(1, 1, 1), rt.Dim3(1, 1, 1), 0, None, None) == -6
    with rt.Buffer(4) as buf:
        with pytest.raises(rt.LudaError) as err:
            increment.enqueue(1, 0xffffffff, buf, 1)
        assert err.value.code == -1
    s = rt.Stream()
    stale = C.c_void_p(s.handle.value)
    s.close()
    with rt.Stream():
        assert api.luStreamQuery(stale) == -7


def test_metadata_and_malformed_abi(rt, increment):
    api = rt._api()
    info, count = C.POINTER(rt.ArgInfo)(), C.c_uint32()
    rt._check(api.luFunctionGetArgInfo(C.byref(info), C.byref(count), increment.handle))
    assert count.value == 2
    assert (info[0].kind, info[0].bindIndex, info[0].ordinal) == (0, 0, 0)
    assert (info[1].kind, info[1].bindIndex, info[1].size, info[1].offset) == (1, 1, 4, 0)
    for abi in (b'{}', b'[]', b'null', b'{', b'{"abi_version":1,"kernels":[42]}'):
        assert api.luModuleLoadData(C.byref(C.c_void_p()), b'invalid msl', abi) == -5
    for mutate in ('buffer', 'ordinal', 'offset'):
        abi = json.loads(json.dumps(increment.module.abi))
        k = abi['kernels'][0]
        if mutate == 'buffer':
            k['scalar_buffer']['buffer'] = 0
        elif mutate == 'ordinal':
            k['scalar_buffer']['fields'][0]['argument_index'] = 0
        else:
            k['scalar_buffer']['fields'][0]['offset'] = 4
        with pytest.raises(rt.LudaError) as err:
            rt.Module(increment.module.msl, abi)
        assert err.value.code == -5


def test_callback_once_and_reentrant(rt, increment):
    calls = []
    callback_type = C.CFUNCTYPE(None, C.c_void_p)
    @callback_type
    def callback(data):
        calls.append((data, rt.debug_command_buffer_count()))
    with rt.Buffer(4) as buf, rt.Stream() as stream:
        buf.memset()
        increment.enqueue(1, 1, buf, 1, stream=stream)
        rt._check(rt._api().luStreamAddCallback(stream.handle, C.cast(callback, C.c_void_p), 17))
        out = np.zeros(1, np.uint32)
        buf.copy_to(out)
        assert out[0] == 1 and len(calls) == 1 and calls[0][0] == 17


def test_context_ownership_and_destruction(rt):
    api = rt._api()
    other = C.c_void_p()
    rt._check(api.luCtxCreate(C.byref(other), 0, rt._dev))
    ptr = C.c_uint64()
    stream = C.c_void_p()
    rt._check(api.luMemAlloc(C.byref(ptr), 4))
    rt._check(api.luStreamCreate(C.byref(stream)))
    rt._check(api.luCtxSetCurrent(rt._ctx))
    assert api.luMemFree(ptr.value) == -1
    assert api.luStreamQuery(stream) == -7
    rt._check(api.luCtxDestroy(other))
    assert api.luCtxSetCurrent(other) == -10
    assert api.luStreamQuery(stream) == -7


def test_scalar_values_copied_at_enqueue(rt, increment):
    out = np.zeros(128, np.uint32)
    with rt.Buffer.from_numpy(out) as buf:
        for n in range(1, 129):
            increment.enqueue(1, 128, buf, n)
        buf.copy_to(out)
        np.testing.assert_array_equal(out, np.arange(128, 0, -1, dtype=np.uint32))


def test_numpy_noncontiguous_copyback(rt, increment):
    out = np.zeros((128, 2), np.uint32)
    increment[1, 128](out[:, 1], 128)
    np.testing.assert_array_equal(out[:, 0], np.zeros(128, np.uint32))
    np.testing.assert_array_equal(out[:, 1], np.ones(128, np.uint32))
