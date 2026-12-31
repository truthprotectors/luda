"""Linux CPU tests. Each collective/dtype job uses four spawned processes."""
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIZES = (1, 7, 1_000_003)


@pytest.fixture(scope="session", autouse=True)
def build_lccl():
    subprocess.run([str(ROOT / "lccl/build.sh")], check=True)


def endpoint(n=4):
    # Reserve a contiguous range while selecting it. The listener test jobs are serial.
    for _ in range(100):
        sockets = []
        try:
            s = socket.socket()
            s.bind(("0.0.0.0", 0))
            sockets.append(s)
            port = s.getsockname()[1]
            if port + n > 65535:
                continue
            for p in range(port + 1, port + n + 1):
                s = socket.socket()
                sockets.append(s)
                s.bind(("0.0.0.0", p))
            return f"127.0.0.1:{port}"
        except OSError:
            pass
        finally:
            for s in sockets:
                s.close()
    raise RuntimeError("could not reserve ports")


def pack(a, dtype):
    a = np.asarray(a, np.float32)
    if dtype == "bf16":
        b = a.view(np.uint32)
        return ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype(np.uint16)
    return a.astype(np.float32 if dtype == "f32" else np.float16)


def unpack(a, dtype):
    if dtype == "bf16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def data(rank, count, dtype):
    # Exactly representable values, plus negative inputs and nonuniform rank values.
    return pack(((np.arange(count) % 97) - 48 + rank * 3) / 32, dtype)


def reference(arrays, dtype, op):
    f = np.stack([unpack(a, dtype) for a in arrays])
    red = {"sum": lambda: f.sum(axis=0), "avg": lambda: f.mean(axis=0), "max": lambda: f.max(axis=0)}[op]()
    return pack(red, dtype)


def assert_equal(a, b, dtype):
    np.testing.assert_array_equal(unpack(a, dtype), unpack(b, dtype))


def install_numpy_mlx():
    """Only MLX array/tree plumbing is emulated; dist.py and TCP LCCL are real."""
    mx = types.ModuleType("mlx.core")
    mx.array = np.array
    mx.cpu = "cpu"
    mx.float32 = np.float32
    mx.concatenate = np.concatenate
    mx.eval = lambda *args: None
    class Stream:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass
    mx.stream = lambda _: Stream()
    utils = types.ModuleType("mlx.utils")
    def flatten(tree, prefix=""):
        if isinstance(tree, dict):
            return [(p, v) for k, x in tree.items() for p, v in flatten(x, f"{prefix}.{k}".strip("."))]
        return [(prefix, tree)]
    def unflatten(flat):
        result = {}
        for key, value in flat:
            node = result
            parts = key.split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
        return result
    utils.tree_flatten, utils.tree_unflatten = flatten, unflatten
    utils.tree_map = lambda fn, tree: unflatten([(k, fn(v)) for k, v in flatten(tree)])
    mlx = types.ModuleType("mlx")
    mlx.core = mx
    sys.modules.update({"mlx": mlx, "mlx.core": mx, "mlx.utils": utils})


def worker(rank, bootstrap, collective, dtype, results, mesh=None, streams=3, world=4):
    try:
        os.environ["LCCL_STREAMS"] = str(streams)
        os.environ["LCCL_TIMEOUT_S"] = "10"
        from luda.lccl import Comm
        if collective == "chunk_mismatch":
            from luda.lccl import LCCLError
            os.environ["LCCL_CHUNK"] = str(65536 * (rank + 1))
            with pytest.raises(LCCLError):
                Comm(world, rank, mesh, bootstrap)
            results.put((rank, None))
            return
        with Comm(world, rank, mesh, bootstrap) as comm:
            if collective == "trainer":
                install_numpy_mlx()
                from luda import dist
                import luda.lccl as binding
                binding._ENV_COMM = comm
                os.environ["LUDA_COLLECTIVES"] = "lccl"
                grads = {"layer": {"a": data(rank, 7, "f32").reshape(1, 7), "b": data(rank, 1_000_003, "f32")},
                         "half": data(rank, 7, "f16")}
                out = dist.average_gradients(grads, bucket_bytes=64)
                for key, value in dist.tree_flatten(out):
                    values = [dict(dist.tree_flatten({"layer": {"a": data(r, 7, "f32").reshape(1, 7),
                              "b": data(r, 1_000_003, "f32")}, "half": data(r, 7, "f16")}))[key] for r in range(world)]
                    expected = np.stack(values).astype(np.float32).mean(0).astype(value.dtype)
                    np.testing.assert_array_equal(value, expected)
                assert_equal(dist.all_reduce(data(rank, 7, "f32"), "mean"),
                             reference([data(r, 7, "f32") for r in range(world)], "f32", "avg"), "f32")
                np.testing.assert_array_equal(dist.all_gather(data(rank, 7, "f32")), np.concatenate([data(r, 7, "f32") for r in range(world)]))
                tree = dist.broadcast_tree({"a": data(rank, 7, "f32")}, src=2)
                np.testing.assert_array_equal(tree["a"], data(2, 7, "f32"))
            elif collective == "accumulation":
                small = 2 ** (-8 if dtype == "bf16" else -11)
                values = [1.0, small, small, 0.0]
                a = pack([values[rank]] * 7, dtype)
                expected = pack([sum(values)] * 7, dtype)
                assert_equal(comm.all_reduce(a), expected, dtype)
                # General random data vs a float64 sum of the actual wire values.
                arrays = [pack(np.random.default_rng(r).normal(size=100003), dtype) for r in range(world)]
                ref = np.stack([unpack(a, dtype).astype(np.float64) for a in arrays]).sum(0)
                actual = unpack(comm.all_reduce(arrays[rank]), dtype)
                tol = {"f32": 2e-6, "f16": 0.004, "bf16": 0.04}[dtype]
                np.testing.assert_allclose(actual, ref, atol=tol, rtol=tol)
            elif collective == "mismatch":
                from luda.lccl import LCCLError
                try:
                    comm.all_reduce(data(rank, 7 + rank, dtype))
                except LCCLError:
                    pass
                else:
                    raise AssertionError("mismatch was accepted")
                with pytest.raises(LCCLError):
                    comm.barrier()
                results.put((rank, None))
                return
            else:
                for size in (0, *SIZES):
                    if collective == "barrier":
                        comm.barrier()
                    elif collective == "all_gather":
                        x = data(rank, size, dtype)
                        y = comm.all_gather(x)
                        assert_equal(y, np.concatenate([data(r, size, dtype) for r in range(world)]), dtype)
                    elif collective == "broadcast":
                        for root in range(world):
                            x = data(rank, size, dtype)
                            assert_equal(comm.broadcast(x, root), data(root, size, dtype), dtype)
                            assert_equal(comm.broadcast(x, root, out=x), data(root, size, dtype), dtype)
                    else:
                        total = size * world if collective == "reduce_scatter" else size
                        arrays = [data(r, total, dtype) for r in range(world)]
                        for op in ("sum", "avg", "max"):
                            expected = reference(arrays, dtype, op)
                            if collective == "reduce_scatter":
                                expected = expected[rank * size:(rank + 1) * size]
                            fn = getattr(comm, collective)
                            assert_equal(fn(arrays[rank], op), expected, dtype)
                            if collective == "reduce_scatter":
                                x = arrays[rank].copy()
                                assert_equal(fn(x, op, out=x[:size]), expected, dtype)
                            if collective == "all_reduce":
                                x = arrays[rank].copy()
                                assert_equal(fn(x, op, out=x), expected, dtype)
            comm.barrier()
        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))


def run_job(collective, dtype="f32", mesh=None, streams=3, world=4):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    boot = endpoint(world)
    procs = [ctx.Process(target=worker, args=(r, boot, collective, dtype, results, mesh, streams, world)) for r in range(world)]
    for p in procs:
        p.start()
    try:
        messages = [results.get(timeout=90) for _ in procs]
        for p in procs:
            p.join(5)
        assert all(p.exitcode == 0 for p in procs)
        assert not [error for _, error in messages if error], messages
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join()
        results.close()


@pytest.mark.parametrize("collective", ["all_reduce", "reduce_scatter", "all_gather", "broadcast", "barrier"])
@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_collectives(collective, dtype):
    run_job(collective, dtype)


def test_average_gradients_numpy_equivalence():
    run_job("trainer")


@pytest.mark.parametrize("streams", [1, 4])
def test_stream_counts(streams):
    run_job("all_reduce", streams=streams)


@pytest.mark.parametrize("world", [1, 2, 3])
def test_other_world_sizes(world):
    run_job("all_reduce", world=world)


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS lo0 only answers 127.0.0.1, not the rest of 127/8; real meshes are tested on the TB5 links")
def test_mesh_addresses(tmp_path):
    import json
    # Distinct loopback aliases test both local binding and reciprocal addressing.
    links = {str(i): {str(j): f"127.{i+1}.{j+1}.1" for j in range(4) if i != j} for i in range(4)}
    mesh = tmp_path / "mesh.json"
    mesh.write_text(json.dumps({"links": links}))
    run_job("all_reduce", mesh=str(mesh))


def failed_peer_worker(rank, boot, ready, go, results):
    try:
        os.environ["LCCL_TIMEOUT_S"] = "2"
        from luda.lccl import Comm, LCCLError
        with Comm(4, rank, bootstrap=boot) as comm:
            ready.put(rank)
            if rank == 3:
                # Killing a multiprocessing.Condition waiter can deadlock notify.
                # The victim must not own/wait on shared Python synchronization.
                while True:
                    time.sleep(1)
            go.wait(15)
            start = time.monotonic()
            try:
                comm.all_reduce(np.ones(1_000_003, np.float32))
            except LCCLError:
                results.put((rank, time.monotonic() - start, None))
            else:
                results.put((rank, 99, "expected a peer error"))
    except BaseException:
        results.put((rank, 99, traceback.format_exc()))


@pytest.mark.parametrize("failure", ["kill", "stall"])
def test_peer_failure_deadline(failure):
    ctx = mp.get_context("spawn")
    ready, results, go = ctx.Queue(), ctx.Queue(), ctx.Event()
    boot = endpoint()
    procs = [ctx.Process(target=failed_peer_worker, args=(r, boot, ready, go, results)) for r in range(4)]
    for p in procs:
        p.start()
    try:
        assert sorted(ready.get(timeout=20) for _ in procs) == list(range(4))
        if failure == "kill":
            procs[3].kill()
            procs[3].join(5)
        else:
            os.kill(procs[3].pid, signal.SIGSTOP)
        go.set()
        messages = [results.get(timeout=6) for _ in range(3)]
        assert all(error is None and elapsed < 2.5 for _, elapsed, error in messages), messages
    finally:
        for p in procs:
            if p.is_alive():
                p.kill()
            p.join()
        ready.close()
        results.close()


def test_init_missing_peer(monkeypatch):
    from luda.lccl import Comm, LCCLError
    monkeypatch.setenv("LCCL_TIMEOUT_S", "1")
    start = time.monotonic()
    with pytest.raises(LCCLError, match="deadline"):
        Comm(2, 0, bootstrap=endpoint())
    assert time.monotonic() - start < 1.5


def test_validation_and_half_conversions():
    from luda.lccl import Comm, LCCLError
    with Comm(bootstrap=endpoint()) as comm:
        # Every half bit pattern round trips through fp32 CPU accumulation.
        bits = np.arange(65536, dtype=np.uint16)
        a = bits.view(np.float16)
        y = comm.all_reduce(a)
        np.testing.assert_array_equal(y[~np.isnan(a)], a[~np.isnan(a)])
        assert np.isnan(y[np.isnan(a)]).all()
        with pytest.raises(ValueError, match="contiguous"):
            comm.all_reduce(np.ones(12, np.float32)[::2])
        with pytest.raises(TypeError):
            comm.all_reduce(np.ones(7, np.float64))
    with pytest.raises(LCCLError, match="closed"):
        comm.barrier()


def test_invalid_mesh(tmp_path):
    from luda.lccl import Comm, LCCLError
    mesh = tmp_path / "bad.json"
    mesh.write_text('{"links": {}}')
    with pytest.raises(LCCLError, match="invalid"):
        Comm(4, 0, str(mesh), endpoint())


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_fp32_accumulation(dtype):
    run_job("accumulation", dtype)


def test_collective_mismatch():
    run_job("mismatch")


@pytest.mark.parametrize("raw", [False, True])
def test_perf_cli(raw):
    boot = endpoint(3)
    procs = []
    try:
        for rank in range(3):
            env = dict(os.environ, MLX_RANK=str(rank), MLX_WORLD_SIZE="3", LUDA_LCCL_BOOTSTRAP=boot)
            if raw:
                env["LCCL_CHUNK"] = "65536"
            procs.append(subprocess.Popen([sys.executable, "-m", "luda.lccl_perf", "-b", "8", "-e", "1M",
                                           "-f", "8", "-i", "1", "-w", "0"] + (["--raw-tcp"] if raw else []), cwd=ROOT, env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        outputs = [p.communicate(timeout=30) for p in procs]
        assert all(p.returncode == 0 for p in procs), outputs
        assert "OK" in outputs[0][0] and "FAIL" not in outputs[0][0]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()


@pytest.mark.parametrize("chunk", [65536, 8388608])
def test_chunk_sizes(monkeypatch, chunk):
    monkeypatch.setenv("LCCL_CHUNK", str(chunk))
    run_job("all_reduce")


def test_chunk_mismatch():
    run_job("chunk_mismatch")
