"""ZeRO-1/ZeRO-2 optimizer sharding tests.

World 1 runs in-process. Multi-rank jobs spawn LCCL processes on 127.0.0.1 exactly
like tests/test_lccl.py (LUDA_COLLECTIVES=lccl, ranks find each other via a bootstrap
endpoint taken from the environment).
"""
import math
import multiprocessing as mp
import os
import socket
import traceback
from pathlib import Path

import numpy as np
import pytest

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from luda.zero import ZeroOptimizer


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 2)

    def __call__(self, x):
        return self.fc2(mx.tanh(self.fc1(x)))


def _batch(rank, step):
    """Deterministic per-rank data: every rank sees a different batch."""
    rng = np.random.default_rng(10_000 * rank + step)
    x = mx.array(rng.normal(size=(6, 4)), dtype=mx.float32)
    y = mx.array(rng.normal(size=(6, 2)), dtype=mx.float32)
    return x, y


def _loss(model, x, y):
    return mx.square(model(x) - y).mean()


def _tree_allclose(a, b, atol=1e-5):
    for (ka, va), (kb, vb) in zip(tree_flatten(a), tree_flatten(b)):
        assert ka == kb
        np.testing.assert_allclose(np.asarray(va), np.asarray(vb), atol=atol, rtol=atol)


def _fresh(model):
    clone = Tiny()
    clone.update(tree_unflatten(tree_flatten(model.parameters())))
    return clone


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("bias_correction", [False, True])
def test_zero_world1_matches_adamw(stage, bias_correction):
    mx.random.seed(7)
    model = Tiny()
    ref = _fresh(model)

    lr = optim.cosine_decay(3e-3, 100, 1e-4)   # schedule callable, like train.py uses
    kw = dict(betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05, bias_correction=bias_correction)
    opt = ZeroOptimizer(learning_rate=lr, stage=stage, **kw)
    ref_opt = optim.AdamW(learning_rate=lr, **kw)

    vg = nn.value_and_grad(model, _loss)
    rvg = nn.value_and_grad(ref, _loss)
    for step in range(5):
        x, y = _batch(0, step)
        _, grads = vg(model, x, y)
        opt.update(model, grads)
        _, rgrads = rvg(ref, x, y)
        ref_opt.update(ref, rgrads)
        mx.eval(model.trainable_parameters(), ref.trainable_parameters())

    _tree_allclose(model.trainable_parameters(), ref.trainable_parameters())
    assert opt.step == ref_opt.step.item() == 5
    assert float(opt.learning_rate) == float(ref_opt.learning_rate)
    n = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    sd = opt.state_dict()
    assert sd["m"].size == sd["v"].size == n   # world 1: the shard is the whole buffer


@pytest.mark.parametrize("stage", [1, 2])
def test_zero_world1_clip(stage):
    mx.random.seed(3)
    model = Tiny()
    ref = _fresh(model)
    clip = 0.5
    opt = ZeroOptimizer(learning_rate=1e-2, weight_decay=0.01, stage=stage, clip=clip)
    ref_opt = optim.AdamW(learning_rate=1e-2, weight_decay=0.01)

    vg = nn.value_and_grad(model, _loss)
    rvg = nn.value_and_grad(ref, _loss)
    for step in range(5):
        x, y = _batch(0, step)
        _, grads = vg(model, x, y)
        opt.update(model, grads)
        _, rgrads = rvg(ref, x, y)
        rgrads, _ = optim.clip_grad_norm(rgrads, clip)   # reference clips the global norm
        ref_opt.update(ref, rgrads)
        mx.eval(model.trainable_parameters(), ref.trainable_parameters())

    _tree_allclose(model.trainable_parameters(), ref.trainable_parameters())


def test_zero_checkpoint_roundtrip(tmp_path):
    mx.random.seed(11)
    model = Tiny()
    opt = ZeroOptimizer(learning_rate=2e-3, weight_decay=0.02, stage=1)

    def train(m, o, start, steps):
        mvg = nn.value_and_grad(m, _loss)
        for step in range(start, start + steps):
            x, y = _batch(0, step)
            _, grads = mvg(m, x, y)
            o.update(m, grads)
        mx.eval(m.trainable_parameters())

    train(model, opt, 0, 5)
    f = tmp_path / "optimizer.rank0.safetensors"
    mx.save_safetensors(str(f), opt.state_dict())

    fresh = _fresh(model)   # params as of step 5, like adapters.safetensors would give
    opt2 = ZeroOptimizer(learning_rate=2e-3, weight_decay=0.02, stage=1)
    opt2.init(fresh.trainable_parameters())
    opt2.load_state_dict(mx.load(str(f)))
    train(fresh, opt2, 5, 2)

    train(model, opt, 5, 2)   # uninterrupted reference
    _tree_allclose(fresh.trainable_parameters(), model.trainable_parameters())
    assert opt2.step == 7


def endpoint(n=4):
    # Reserve a contiguous port range while selecting it (same helper as tests/test_lccl.py).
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


def zero_worker(rank, world, bootstrap, stage, clip, results):
    try:
        os.environ["LUDA_COLLECTIVES"] = "lccl"
        os.environ["MLX_RANK"] = str(rank)
        os.environ["MLX_WORLD_SIZE"] = str(world)
        os.environ["LUDA_LCCL_BOOTSTRAP"] = bootstrap
        os.environ["LCCL_TIMEOUT_S"] = "10"
        from luda import dist  # noqa: F401  env-based group; every collective goes through LCCL

        mx.random.seed(5)
        model = Tiny()
        init_params = tree_unflatten(tree_flatten(model.parameters()))
        n_total = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
        opt = ZeroOptimizer(learning_rate=1e-2, betas=(0.9, 0.95), weight_decay=0.02,
                            stage=stage, clip=clip)

        vg = nn.value_and_grad(model, _loss)
        for step in range(5):
            x, y = _batch(rank, step)   # different data on every rank
            _, grads = vg(model, x, y)
            opt.update(model, grads)
        mx.eval(model.trainable_parameters())

        # single-process reference that averages the same per-rank gradients
        ref = Tiny()
        ref.update(tree_unflatten(tree_flatten(init_params)))
        ref_opt = optim.AdamW(learning_rate=1e-2, betas=(0.9, 0.95), weight_decay=0.02)
        rvg = nn.value_and_grad(ref, _loss)
        for step in range(5):
            acc = None
            for r in range(world):
                x, y = _batch(r, step)
                _, g = rvg(ref, x, y)
                acc = g if acc is None else tree_map(mx.add, acc, g)
            acc = tree_map(lambda a: a / world, acc)
            if clip > 0:
                acc, _ = optim.clip_grad_norm(acc, clip)
            ref_opt.update(ref, acc)
        mx.eval(ref.trainable_parameters())

        _tree_allclose(model.trainable_parameters(), ref.trainable_parameters())

        # each rank holds only ceil(N/world) elements per moment
        sd = opt.state_dict()
        expect = math.ceil(n_total / world)
        assert sd["m"].size == expect and sd["v"].size == expect, (sd["m"].size, sd["v"].size, expect)
        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))


def ckpt_worker(rank, world, bootstrap, out, results):
    """save_checkpoint/load_checkpoint through luda.train at world>1: one shard file per rank."""
    try:
        import types
        os.environ["LUDA_COLLECTIVES"] = "lccl"
        os.environ["MLX_RANK"] = str(rank)
        os.environ["MLX_WORLD_SIZE"] = str(world)
        os.environ["LUDA_LCCL_BOOTSTRAP"] = bootstrap
        os.environ["LCCL_TIMEOUT_S"] = "10"
        from luda import dist  # noqa: F401
        from luda.train import save_checkpoint, load_checkpoint

        cfg = types.SimpleNamespace(out=str(out), seed=0)

        def train_steps(m, o, start, steps):
            vg = nn.value_and_grad(m, _loss)
            for step in range(start, start + steps):
                x, y = _batch(rank, step)
                _, grads = vg(m, x, y)
                o.update(m, grads)
            mx.eval(m.trainable_parameters())

        mx.random.seed(9)
        uninterrupted = Tiny()
        u_opt = ZeroOptimizer(learning_rate=2e-3, weight_decay=0.01, stage=1)
        train_steps(uninterrupted, u_opt, 0, 5)

        mx.random.seed(9)
        model = Tiny()   # same init as `uninterrupted`
        opt = ZeroOptimizer(learning_rate=2e-3, weight_decay=0.01, stage=1)
        train_steps(model, opt, 0, 3)
        save_checkpoint(model, opt, 3, cfg, {})
        dist.barrier()

        files = {p.name for p in (Path(out) / "checkpoint").iterdir()}
        assert f"optimizer.rank{rank}.safetensors" in files, files
        assert "optimizer.safetensors" not in files, files   # no full-replica optimizer file

        mx.random.seed(9)
        resumed = Tiny()   # same init again
        opt2 = ZeroOptimizer(learning_rate=2e-3, weight_decay=0.01, stage=1)
        step = load_checkpoint(resumed, opt2, cfg)
        assert step == 3, step
        train_steps(resumed, opt2, 3, 2)

        _tree_allclose(resumed.trainable_parameters(), uninterrupted.trainable_parameters())
        assert opt2.step == 5
        results.put((rank, None))
    except BaseException:
        results.put((rank, traceback.format_exc()))


def run_zero_job(world, stage, clip=0.0):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    boot = endpoint(world)
    procs = [ctx.Process(target=zero_worker, args=(r, world, boot, stage, clip, results))
             for r in range(world)]
    for p in procs:
        p.start()
    try:
        messages = [results.get(timeout=120) for _ in procs]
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


@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("stage", [1, 2])
def test_zero_multiprocess(world, stage):
    run_zero_job(world, stage)


def test_zero_multiprocess_clip():
    run_zero_job(2, 2, clip=0.5)


def test_zero_train_checkpoint_multiprocess(tmp_path):
    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    boot = endpoint(2)
    out = tmp_path / "out"
    procs = [ctx.Process(target=ckpt_worker, args=(r, 2, boot, out, results)) for r in range(2)]
    for p in procs:
        p.start()
    try:
        messages = [results.get(timeout=120) for _ in procs]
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
