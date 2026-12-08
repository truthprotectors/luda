"""Source/ABI acceptance on Linux; these do not assert Metal GPU correctness."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from luda.ludacc import CompileError, compile_file

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
VALID = ['vector_add', 'saxpy', 'index_2d', 'reduction', 'math_types', 'dynamic_shared', 'helper_shared', 'helper_dynamic', 'warp_reduce', 'warp_votes', 'warp_widths', 'warp_exchange']
REJECTED = [
    ('divergent_barrier', 'divergent', 2),
    ('divergent_alias', 'divergent', 2),
    ('divergent_helper', 'divergent', 2),
    ('divergent_helper_param', 'divergent', 1),
    ('ambiguous_space', 'ambiguous', 2),
    ('unknown_space', 'unsupported construct', 2),
    ('multiple_dynamic', 'only one extern', 1),
    ('partial_mask', 'partial masks', 2),
    ('variable_mask', 'full mask', 2),
    ('warp_width', 'shuffle width', 2),
    ('variable_width', 'shuffle width', 2),
    ('divergent_warp', 'divergent', 2),
    ('early_warp_exit', 'early exits', 2),
    ('divergent_loop', 'divergent', 2),
    ('control_taint', 'divergent', 2),
    ('recursion', 'recursion is unsupported', 2),
    ('mutual_recursion', 'recursion is unsupported', 3),
    ('asm', 'inline PTX/asm is unsupported', 2),
    ('pointer_pointer', 'pointer-to-pointer kernel parameters', 2),
    ('device_launch', 'device-side kernel launches', 3),
    ('wmma', 'wmma/mma', 2),
    ('mma', 'wmma/mma', 2),
    ('cp_async', 'cp.async', 2),
    ('cooperative_groups', 'cooperative groups', 2),
    ('printf', 'device printf', 2),
    ('constant', '__constant__ symbols', 2),
    ('double', 'double/FP64', 2),
    ('fp64_literal', 'double/FP64', 2),
    ('textures', 'textures are unsupported', 2),
]


@pytest.mark.parametrize('name', VALID)
def test_snapshot(name):
    source = HERE / 'kernels' / (name + '.cu')
    result = compile_file(source)
    assert result == compile_file(source)
    for text, suffix in zip(result, ['.metal', '.abi.json']):
        assert text == (HERE / 'expected' / (name + suffix)).read_text()


@pytest.mark.parametrize('name,message,line', REJECTED)
def test_rejection(name, message, line):
    source = HERE / 'kernels' / ('reject_' + name + '.cu')
    with pytest.raises(CompileError) as error:
        compile_file(source)
    assert message in str(error.value)
    assert str(error.value).startswith(f'{source.resolve()}:{line}:')
    assert ': error: ' in str(error.value)


def test_explicit_layout_and_argument_order():
    _, abi = compile_file(HERE / 'kernels/math_types.cu')
    kernel = json.loads(abi)['kernels'][0]
    packet = kernel['scalar_buffer']
    assert packet['buffer'] == 2
    assert [(f['offset'], f['size'], f['alignment']) for f in packet['fields']] == [
        (0, 1, 1), (16, 16, 16), (32, 2, 2), (36, 4, 4)]
    assert (packet['size'], packet['alignment']) == (48, 16)
    _, abi = compile_file(HERE / 'kernels/saxpy.cu')
    kernel = json.loads(abi)['kernels'][0]
    assert [(p['argument_index'], p['buffer']) for p in kernel['pointers']] == [(0, 0), (2, 1)]
    assert [f['argument_index'] for f in kernel['scalar_buffer']['fields']] == [1, 3]


@pytest.mark.parametrize('name', VALID)
def test_cli(name, tmp_path):
    msl, abi = tmp_path / 'out.metal', tmp_path / 'out.abi.json'
    process = subprocess.run([sys.executable, '-m', 'luda.ludacc',
                              str(HERE / 'kernels' / (name + '.cu')),
                              '--emit-msl', str(msl), '--emit-abi', str(abi)],
                             cwd=ROOT, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    assert msl.read_text() == (HERE / 'expected' / (name + '.metal')).read_text()
    assert abi.read_text() == (HERE / 'expected' / (name + '.abi.json')).read_text()


def test_cli_failure_preserves_outputs(tmp_path):
    msl, abi = tmp_path / 'out.metal', tmp_path / 'out.abi.json'
    msl.write_text('old MSL')
    abi.write_text('old ABI')
    process = subprocess.run([sys.executable, '-m', 'luda.ludacc',
                              str(HERE / 'kernels/reject_printf.cu'),
                              '--emit-msl', str(msl), '--emit-abi', str(abi)],
                             cwd=ROOT, capture_output=True, text=True)
    assert process.returncode == 1
    assert 'reject_printf.cu:2:5: error: device printf' in process.stderr
    assert 'Traceback' not in process.stderr
    assert msl.read_text() == 'old MSL'
    assert abi.read_text() == 'old ABI'


def test_scope_comments_mutable_scalars_and_utf8(tmp_path):
    path = tmp_path / 'scope.cu'
    path.write_text('''// π: printf, double, cp.async and asm in comments are harmless.
__global__ void scope(float* out, int n) {
    // threadIdx and __shared__ must remain unchanged here.
    n += 1;
    { int n = 7; out[0] = n; }
    out[1] = n;
}
''')
    msl, _ = compile_file(path)
    assert '// threadIdx and __shared__ must remain unchanged here.' in msl
    assert 'int n = __ludacc_args.n;' in msl
    assert 'n += 1;' in msl
    assert '{ int n = 7; out[0] = n; }' in msl


def test_multiple_kernels_and_empty_scalar_packet(tmp_path):
    path = tmp_path / 'multi.cu'
    path.write_text('__global__ void first() {}\n__global__ void second(int n) {}\n')
    msl, abi = compile_file(path)
    first, second = json.loads(abi)['kernels']
    assert first['scalar_buffer'] is None
    assert second['scalar_buffer']['buffer'] == 0
    assert msl.count('#include <metal_stdlib>') == 1


@pytest.mark.parametrize('source,message', [
    ('__global__ void bad(float* x) { x[0] = missing; }', 'Clang:'),
    ('__global__ void bad(float* x) { atomicAdd(x, 1.0f); }', 'Clang:'),
    ('__global__ void bad(float* x) { float* local = x; }', 'unsupported type'),
    ('#define FOO 1\n__global__ void bad() {}', 'preprocessor directives'),
    ('typedef float* Ptr;\n__global__ void bad(Ptr* p) {}', 'pointer-to-pointer'),
])
def test_fail_closed(tmp_path, source, message):
    path = tmp_path / 'bad.cu'
    path.write_text(source)
    with pytest.raises(CompileError, match=message):
        compile_file(path)


def test_half_local_types_and_shadowing(tmp_path):
    path = tmp_path / 'half.cu'
    path.write_text('''__global__ void halves(half* out) {
    __half value = __half(1.0f);
    out[0] = value;
    { int __half = 1; out[1] = half(__half); }
}
''')
    msl, _ = compile_file(path)
    assert 'half value = half(1.0f);' in msl
    assert 'int __half = 1; out[1] = half(__half);' in msl


def test_custom_include_rejected(tmp_path):
    header = tmp_path / 'custom.h'
    header.write_text('#define INDEX threadIdx.x\n')
    path = tmp_path / 'include.cu'
    path.write_text('#include "custom.h"\n__global__ void k(int* p) { p[0] = INDEX; }')
    with pytest.raises(CompileError, match='only bundled'):
        compile_file(path)


def test_shared_initializer_rejected(tmp_path):
    path = tmp_path / 'shared.cu'
    path.write_text('__global__ void k() { __shared__ float x[4] = {}; }')
    # Clang may reject CUDA shared initialization before subset validation.
    with pytest.raises(CompileError, match='initializ'):
        compile_file(path)


def test_shared_and_warp_abi_contract():
    for name in ('dynamic_shared', 'helper_dynamic'):
        _, abi = compile_file(HERE / 'kernels' / (name + '.cu'))
        k = json.loads(abi)['kernels'][0]
        assert k['dynamic_shared_alignment'] == 16
        assert k['dynamic_shared'] == {'buffer': 0, 'size': 'launch', 'alignment': 16}
    for name in ('warp_reduce', 'warp_votes', 'warp_widths', 'warp_exchange'):
        _, abi = compile_file(HERE / 'kernels' / (name + '.cu'))
        assert json.loads(abi)['kernels'][0]['required_simd_width'] == 32


@pytest.mark.parametrize('source,message', [
    ('__global__ void k() { int t=0; threadIdx.x && (t=1); if(t) __syncthreads(); }', 'divergent'),
    ('__global__ void k() { for (int i=0;i<2;++i) { __syncthreads(); if(threadIdx.x) return; } }', 'early exits'),
    ('__global__ void k(int* p) { if(p[threadIdx.x]) __syncthreads(); }', 'divergent'),
    ('__device__ int barrier() { __syncthreads(); return 1; } __global__ void k() { threadIdx.x && barrier(); }', 'divergent'),
    ('__global__ void k(half* p) { p[0] = __shfl_sync(0xffffffffu, p[0], 0); }', '32-bit scalar|Clang:'),
])
def test_collective_fail_closed(tmp_path, source, message):
    path = tmp_path / 'bad.cu'
    path.write_text(source)
    with pytest.raises(CompileError, match=message):
        compile_file(path)


@pytest.mark.parametrize('op,args', [
    ('__shfl_sync', ', 1, 0'), ('__shfl_xor_sync', ', 1, 0'),
    ('__shfl_down_sync', ', 1, 0'), ('__shfl_up_sync', ', 1, 0'),
    ('__ballot_sync', ', 1'), ('__any_sync', ', 1'), ('__all_sync', ', 1'),
    ('__syncwarp', ''),
])
def test_all_collectives_reject_partial_mask(tmp_path, op, args):
    path = tmp_path / 'bad.cu'
    path.write_text(f'__global__ void k() {{ {op}(0xffu{args}); }}')
    with pytest.raises(CompileError, match='partial masks'):
        compile_file(path)


def test_uniform_helper_and_constant_expressions(tmp_path):
    path = tmp_path / 'uniform.cu'
    path.write_text('''__device__ void barrier(int n) { if(n) __syncthreads(); }
__global__ void k(int* out, int n) {
    barrier(n);
    const unsigned mask = ~0u;
    const int width = 1 << 3;
    out[threadIdx.x] = __shfl_up_sync(mask, int(threadIdx.x), 1, width);
}''')
    msl, abi = compile_file(path)
    assert 'threadgroup_barrier' in msl
    assert json.loads(abi)['kernels'][0]['required_simd_width'] == 32


def test_builtin_shadowing(tmp_path):
    path = tmp_path / 'shadow.cu'
    path.write_text('__global__ void k(int* out) { int warpSize = 4; out[0] = warpSize; }')
    msl, _ = compile_file(path)
    assert 'out[0] = warpSize;' in msl
