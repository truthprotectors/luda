"""Portable fixtures live here so the tools tests need neither MLX nor a Mac."""
import json
import platform
import subprocess
import sys
from types import SimpleNamespace

import pytest

from luda import prof, smi
from luda.cli import main


IOREG = '''
+-o AGXAccelerator <class IOAccelerator, id 0x100>
  | {
  |   "Device Utilization %" = 99
  |   "PerformanceStatistics" = {"Device Utilization %"=73,"Renderer Utilization %"=71,"In use system memory"=4294967296,"Alloc system memory"=8589934592}
  | }
'''
VM_STAT = '''Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100.
Pages active:                             200.
Pages inactive:                           300.
Pages speculative:                         20.
Pages wired down:                          80.
Pages occupied by compressor:              40.
'''


def test_registry_fixture():
    assert smi.parse_ioreg(IOREG) == [{"utilization_percent": 73, "gpu_memory_in_use_bytes": 2**32}]
    assert smi.parse_ioreg('"PerformanceStatistics" = {"Renderer Utilization %"=0}') == [
        {"utilization_percent": 0, "gpu_memory_in_use_bytes": None}]
    assert smi.parse_ioreg('"Device Utilization %"=99') == []
    assert smi.parse_ioreg('"PerformanceStatistics" = {}')[0]["utilization_percent"] is None
    assert len(smi.parse_ioreg(IOREG + IOREG)) == 2


def test_memory_and_process_fixtures():
    assert smi.parse_vm_stat(VM_STAT, 1024**3) == {
        "used_bytes": 1024**3 - 120 * 16384, "wired_bytes": 80 * 16384}
    assert smi.parse_vm_stat('', None) == {"used_bytes": None, "wired_bytes": None}
    ps = '''12 /usr/bin/python3 python3 -m luda train
13 /env/python python -m mlx_lm.server
14 /bin/bash bash -c python-luda
15 /usr/bin/python3 python3 unrelated.py
'''
    assert [p['pid'] for p in smi.parse_processes(ps)] == [12, 13]


def test_snapshot_fixture(monkeypatch):
    monkeypatch.setattr(smi.platform, 'system', lambda: 'Darwin')
    responses = {
        ('sysctl', '-n', 'hw.memsize'): str(2**36),
        ('sysctl', '-n', 'machdep.cpu.brand_string'): 'Apple M3 Ultra',
        ('sysctl', '-n', 'iogpu.wired_limit_mb'): '49152',
        ('vm_stat',): VM_STAT,
        ('system_profiler', 'SPDisplaysDataType', '-json'): json.dumps(
            {'SPDisplaysDataType': [{'sppci_model': 'Apple M3 Ultra', 'sppci_cores': '80'}]}),
        ('ioreg', '-r', '-d', '1', '-c', 'IOAccelerator'): IOREG,
        ('ps', '-axo', 'pid=,comm=,args='): '42 python3 python3 -m luda train',
    }
    monkeypatch.setattr(smi, '_run', lambda argv: responses[tuple(argv)])
    mlx = SimpleNamespace(device_info=lambda: {'max_recommended_working_set_size': 2**35})
    monkeypatch.setitem(sys.modules, 'mlx', SimpleNamespace(core=mlx))
    monkeypatch.setitem(sys.modules, 'mlx.core', mlx)
    row = smi.snapshot()
    assert row['gpu_core_count'] == 80
    assert row['recommended_working_set_bytes'] == 2**35
    assert row['iogpu.wired_limit_mb'] == 49152
    assert row['utilization_percent'] == 73
    assert row['temperature'] == row['power'] == smi.NA
    assert row['processes'][0]['pid'] == 42
    table = smi.format_table([row])
    assert '73' in table and smi.NA in table and '4.00' in table


def test_fleet_local_remote_failure(tmp_path, monkeypatch):
    hosts = tmp_path / 'fleet.json'
    hosts.write_text(json.dumps([{'ssh': h, 'ips': ['10.88.2.1']} for h in
                                ['127.0.0.1', 'user@mac2', 'user@mac3']]))
    monkeypatch.setattr(smi, 'snapshot', lambda: {'chip': 'local'})
    calls = []

    def remote(argv, **kwargs):
        calls.append(argv)
        assert kwargs['timeout'] == 60
        assert argv[:5] == ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
        assert "cd '/Shared/luda path' && exec '/Shared/luda path/.venv/bin/python'" in argv[-1]
        if argv[-2] == 'user@mac3':
            raise subprocess.TimeoutExpired(argv, 60)
        return '{"chip": "remote"}'

    monkeypatch.setattr(smi.subprocess, 'check_output', remote)
    rows = smi.fleet_snapshot(hosts, '/Shared/luda path')
    assert len(calls) == 2
    assert [row['host'] for row in rows] == ['127.0.0.1', 'user@mac2', 'user@mac3']
    assert rows[0]['chip'] == 'local' and rows[1]['chip'] == 'remote'
    assert 'error' in rows[2]
    assert 'ERROR' in smi.format_table(rows)


def test_loop_json(monkeypatch, capsys):
    monkeypatch.setattr(smi, 'snapshot', lambda: {'chip': 'fixture'})
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(smi.time, 'sleep', sleep)
    main(['smi', '--json', '--loop', '1'])
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [{'chip': 'fixture'}] * 2
    assert sleeps == [1, 1]


@pytest.mark.parametrize('interval', ['0', '-1', 'nan', 'inf'])
def test_bad_loop(interval):
    with pytest.raises(SystemExit) as exc:
        main(['smi', '--loop', interval])
    assert exc.value.code == 2


@pytest.fixture
def imbalance_traces(tmp_path):
    # Synthetic reconstruction of BUILD-PLAN's 14B even-split observations:
    # Mac 2/3 take 7.5/8.1s, Mac 1/4 take .8/1s; transport floor is .3s.
    # Rank 0 = Mac 1. These are fixtures, not claimed original measurements.
    paths = []
    for rank, forward in enumerate([800, 7500, 8100, 1000]):
        events = []
        for step, delta in enumerate([-10, 0, 10]):
            fb = forward + delta
            ar = 8400 - fb
            for name, start, duration in [('forward_backward', step * 9e6, fb),
                                          ('all_reduce', step * 9e6 + fb * 1000, ar)]:
                events.append({'name': name, 'cat': 'luda', 'ph': 'X', 'pid': rank,
                               'tid': 0, 'ts': start, 'dur': duration * 1000})
        path = tmp_path / f'trace.rank{rank}.json'
        path.write_text(json.dumps({'traceEvents': events, 'displayTimeUnit': 'ms'}))
        paths.append(path)
    return paths


def test_14b_imbalance(imbalance_traces, tmp_path, capsys):
    output = tmp_path / 'merged.json'
    result = prof.summarize_traces(imbalance_traces, output)
    assert result['straggler']['rank'] == 2
    assert result['straggler']['median_ms'] == 4250
    assert result['straggler']['excess_ms'] == 3850
    assert result['comm_wait_ms'] == {0: 7300, 1: 600, 2: 0, 3: 7100}
    rows = {r['rank']: r for r in result['regions'] if r['region'] == 'forward_backward'}
    assert rows[1]['mean_ms'] == rows[1]['p50_ms'] == 7500
    assert rows[1]['p95_ms'] == 7509
    merged = json.loads(output.read_text())
    assert len(merged['traceEvents']) == 24
    assert {ev['pid'] for ev in merged['traceEvents']} == set(range(4))
    assert merged['traceEvents'][0]['ts'] == 0
    main(['prof', 'summary', str(tmp_path / 'trace.rank*.json'), '-o', str(output)])
    text = capsys.readouterr().out
    assert 'Straggler: rank 2' in text and '+3850.000 ms' in text
    assert 'Rank 0 comm wait: 7300.000 ms' in text


def test_summary_empty_metadata_and_input_protection(tmp_path):
    path = tmp_path / 'trace.json'
    path.write_text(json.dumps({'traceEvents': [{'ph': 'M', 'name': 'process_name', 'pid': 0,
                                               'args': {'name': 'Mac 1'}}]}))
    with pytest.raises(ValueError, match='overwrite'):
        prof.summarize_traces([path], path)
    summary = prof.summarize_traces([path], tmp_path / 'out.json')
    assert summary['straggler'] is None and summary['comm_wait_ms'] == {}
    assert 'n/a' in prof.format_summary(summary)
    with pytest.raises(FileNotFoundError):
        prof.summarize_traces([tmp_path / 'missing*.json'], tmp_path / 'out.json')


def test_kernel_timer_enabled_disabled_nested(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(prof, 'mx', SimpleNamespace(eval=lambda *args: calls.append(args)))
    with prof.kernel_timer('disabled', inputs=('input',)) as outputs:
        outputs.append('output')
    assert calls == []
    with prof.kernel_timer(path=tmp_path / 'kernels.json') as p:
        with prof.kernel_timer('gemm', inputs=('input',), grid=[1, 1, 1]) as outputs:
            outputs.append('output')
        with prof.profile() as inner:
            assert prof._active_profiler.get() is inner
        assert prof._active_profiler.get() is p
    assert prof._active_profiler.get() is None
    assert calls == [('input',), ('output',)]
    ev = json.loads((tmp_path / 'kernels.json').read_text())['traceEvents'][0]
    assert ev['cat'] == 'kernel' and ev['name'] == 'gemm' and ev['dur'] >= 0
    assert ev['args']['grid'] == [1, 1, 1]


def test_region_activates_and_restores_timer():
    p = prof.Profiler()
    with pytest.raises(ValueError):
        with p.region('forward_backward', sync=False):
            assert prof._active_profiler.get() is p
            raise ValueError('test')
    assert prof._active_profiler.get() is None
    assert p.events[0]['name'] == 'forward_backward'


def test_host_cli_without_mlx(tmp_path):
    path = tmp_path / 'empty.json'
    path.write_text('{"traceEvents": []}')
    result = subprocess.run([sys.executable, '-m', 'luda.cli', 'prof', 'summary', str(path),
                             '-o', str(tmp_path / 'out.json')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'Merged trace:' in result.stdout


@pytest.mark.skipif(platform.system() != 'Darwin', reason='requires Apple Metal')
def test_metal_kernel_and_lublas_hooks(tmp_path):
    mx = pytest.importorskip('mlx.core')
    from luda.kernel import Kernel
    from luda.lublas.linear import QuantLinearK
    from luda.lublas.reference import BLOCK_BYTES
    add = Kernel('tools_add', inputs=['x'], outputs=['y'], source='uint i = LUDA_TID_X; y[i] = x[i] + 1;')
    x = mx.ones((256,))
    with prof.kernel_timer(path=tmp_path / 'gpu.json') as p:
        (y,) = add[(256,), (256,)](x)
        layer = QuantLinearK(mx.zeros((8, BLOCK_BYTES['Q4_K']), dtype=mx.uint8))
        a = mx.ones((1, 256))
        mx.eval(layer(a))
        mx.eval(mx.grad(lambda z: layer(z).sum())(a))
    assert mx.all(y == 2).item()
    names = {ev['name'] for ev in p.events}
    assert {'tools_add', 'lublas_Q4_K_gemm', 'lublas_Q4_K_transpose_gemm'} <= names
    assert all(ev['cat'] == 'kernel' and ev['dur'] > 0 for ev in p.events)


def test_kernel_launch_hook_without_gpu(monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import ModuleType

    calls = []
    out = SimpleNamespace(shape=(4,), dtype='float32')
    fake = ModuleType('mlx.core')
    fake.fast = SimpleNamespace(metal_kernel=lambda **kw: lambda **launch: [out])
    fake.eval = lambda *args: calls.append(args)
    mlx = ModuleType('mlx')
    mlx.core = fake
    monkeypatch.setitem(sys.modules, 'mlx', mlx)
    monkeypatch.setitem(sys.modules, 'mlx.core', fake)
    monkeypatch.setattr(prof, 'mx', fake)
    spec = importlib.util.spec_from_file_location('luda._test_tools_kernel', Path(prof.__file__).with_name('kernel.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    k = module.Kernel('fixture_kernel', ['x'], ['y'], 'y[0] = x[0];')
    assert k[(4,), (4,)](out) == [out]
    assert calls == []
    with prof.kernel_timer() as p:
        assert k[(4,), (4,)](out) == [out]
    assert calls == [(out,), (out,)]
    assert p.events[0]['name'] == 'fixture_kernel'
    assert p.events[0]['cat'] == 'kernel'
    assert p.events[0]['args'] == {'grid': (4, 1, 1), 'block': (4, 1, 1)}
