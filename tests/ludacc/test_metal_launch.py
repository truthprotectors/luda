"""Exercise Metal launch validation/encoding on Linux using a recording encoder."""
from types import SimpleNamespace

import pytest

from luda import metal_rt as rt


@pytest.fixture
def launch(monkeypatch):
    calls = []
    class Encoder:
        def setComputePipelineState_(self, pso): pass
        def setThreadgroupMemoryLength_atIndex_(self, size, slot): calls.append((size, slot))
        def dispatchThreadgroups_threadsPerThreadgroup_(self, grid, block): calls.append((grid, block))
        def endEncoding(self): pass
    cb = SimpleNamespace(computeCommandEncoder=lambda: Encoder(), commit=lambda: None,
                         waitUntilCompleted=lambda: None, status=lambda: 1,
                         GPUEndTime=lambda: 2, GPUStartTime=lambda: 1)
    monkeypatch.setattr(rt, '_dev', SimpleNamespace(maxThreadgroupMemoryLength=lambda: 1024))
    monkeypatch.setattr(rt, '_queue', SimpleNamespace(commandBuffer=lambda: cb))
    k = object.__new__(rt.Kernel)
    k.name, k.args, k.max_threads, k.simd_width = 'test', [], 256, 32
    k.abi = {'dynamic_shared_alignment': 16, 'required_simd_width': 32}
    k.pso = SimpleNamespace(staticThreadgroupMemoryLength=lambda: 128)
    k._Metal = SimpleNamespace(MTLSizeMake=lambda *x: x, MTLCommandBufferStatusCompleted=1)
    return k, calls


def test_dynamic_rounding_and_binding(launch):
    k, calls = launch
    k[2, 64, 17]()
    assert calls == [(32, 0), ((2, 1, 1), (64, 1, 1))]
    calls.clear()
    k.launch((1,), (32,), shared_bytes=896)
    assert calls[0] == (896, 0)


@pytest.mark.parametrize('shared,match', [(0, 'positive shared_bytes'), (-1, 'nonnegative'), (897, 'device limit')])
def test_invalid_shared_memory(launch, shared, match):
    k, calls = launch
    with pytest.raises(ValueError, match=match):
        k[1, 32, shared]()
    assert not calls


@pytest.mark.parametrize('block', [31, 33, (32, 2), (32, 1, 2)])
def test_full_warp_blocks(launch, block):
    k, calls = launch
    with pytest.raises(ValueError, match='1D blocks divisible by 32'):
        k[1, block, 16]()
    assert not calls


def test_wrong_pipeline_width(launch):
    k, calls = launch
    k.simd_width = 64
    with pytest.raises(ValueError, match='SIMD width 32'):
        k[1, 32, 16]()
    assert not calls


def test_no_dynamic_binding_for_static_kernel(launch):
    k, calls = launch
    k.abi = {}
    k[1, 32]()
    assert calls == [((1, 1, 1), (32, 1, 1))]
    with pytest.raises(ValueError, match='no dynamic shared'):
        k[1, 32, 16]()


@pytest.mark.parametrize('dims', [(), (1, 1, 1, 1), 0, -1, (32, 0)])
def test_invalid_dimensions(launch, dims):
    k, _ = launch
    with pytest.raises(ValueError, match='positive integers'):
        k[1, dims, 16]()
